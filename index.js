#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a batch of customer-support emails per invocation.
 *
 * Input  – stdin (or argv[2]): a JSON array of email objects, each shaped:
 *           { messageId, threadId, from, subject, bodyPlain }
 *           Also accepts a single { text: "<JSON-stringified-array>" } wrapper.
 *
 * Required env vars:
 *   SUPABASE_URL, SUPABASE_KEY
 *   ANTHROPIC_API_KEY
 *   GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN
 *   GMAIL_USER          (inbox owner address – used to block self-replies)
 *   SLACK_BOT_TOKEN
 *
 * Optional env vars:
 *   CLAUDE_MODEL               (default: claude-opus-4-7)
 *   SLACK_TECH_INQUIRIES_CHANNEL  (channel ID; falls back to name search)
 *   SLACK_ERRORS_CHANNEL          (channel ID; falls back to name search)
 */

import { createInterface } from 'readline';
import Anthropic from '@anthropic-ai/sdk';
import { google } from 'googleapis';
import { WebClient as Slack } from '@slack/web-api';

// ─── constants ────────────────────────────────────────────────────────────────

const CLAUDE_MODEL = process.env.CLAUDE_MODEL ?? 'claude-opus-4-7';
const TECH_INQUIRIES_CHANNEL = '#tech-inquiries-test';
const ERRORS_CHANNEL = '#errors-test';
const LABEL_HANDLED = 'tech-inquiry-handled';
const LABEL_NEEDS_HUMAN = 'needs-human';

const AUTOMATED_PATTERNS = [
  /no[-.]?reply/i,
  /noreply/i,
  /mailer-daemon/i,
  /postmaster/i,
  /auto[-.]?reply/i,
  /bounced?[-.]?mail/i,
  /delivery[-.]?(status|failure|notification)/i,
  /out[-.]?of[-.]?office/i,
  /\bnotifications?\b/i,
  /calendar[-.]?(notification|invite)/i,
];

// ─── tiny helpers ─────────────────────────────────────────────────────────────

function extractEmail(from) {
  const m = from.match(/<([^>]+)>/);
  return (m ? m[1] : from).trim();
}

function extractFirstName(from) {
  // "Jane Doe <jane@example.com>" → "Jane"
  const m = from.match(/^\s*([A-Za-z][^\s<,]*)/);
  return m ? m[1] : null;
}

async function readStdin() {
  const lines = [];
  const rl = createInterface({ input: process.stdin, terminal: false });
  for await (const line of rl) lines.push(line);
  return lines.join('\n').trim();
}

function jsonLine(obj) {
  process.stdout.write(JSON.stringify(obj) + '\n');
}

// ─── Step 1: parse input ──────────────────────────────────────────────────────

async function parseInput() {
  const raw = process.argv[2] != null ? process.argv[2] : await readStdin();

  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // Accept: raw array, { text: "..." } wrapper, or single object
  let emails;
  if (Array.isArray(data)) {
    emails = data;
  } else if (data != null && typeof data === 'object' && 'text' in data) {
    try {
      const inner = typeof data.text === 'string' ? JSON.parse(data.text) : data.text;
      emails = Array.isArray(inner) ? inner : [inner];
    } catch (e) {
      throw new Error(`JSON parse of "text" field failed: ${e.message}`);
    }
  } else {
    emails = [data];
  }

  return emails.map((email, i) => {
    const { messageId, threadId, from, subject, bodyPlain } = email;
    if (!messageId || !threadId || !from || !subject) {
      throw new Error(
        `Email at index ${i} missing required fields (got: ${Object.keys(email).join(', ')})`,
      );
    }
    return { messageId, threadId, from, subject, bodyPlain: bodyPlain ?? '' };
  });
}

// ─── Step 2: fetch FAQs from Supabase ────────────────────────────────────────

async function fetchFaqs() {
  const url = `${process.env.SUPABASE_URL}/rest/v1/faqs?select=id,question,answer,category,keywords`;
  const res = await fetch(url, {
    headers: {
      apikey: process.env.SUPABASE_KEY,
      Authorization: `Bearer ${process.env.SUPABASE_KEY}`,
    },
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`Supabase returned ${res.status}: ${body}`);
  }

  const faqs = await res.json();
  if (!Array.isArray(faqs) || faqs.length === 0) {
    throw new Error('Supabase returned 0 FAQ rows');
  }

  return faqs;
}

// ─── FAQ matching via Claude ──────────────────────────────────────────────────

async function matchFaq(email, faqs) {
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  const faqList = faqs
    .map(
      (f, i) =>
        `[${i}] id=${f.id}\n` +
        `Q: ${f.question}\n` +
        `Keywords: ${(f.keywords ?? []).join(', ')}`,
    )
    .join('\n\n');

  const systemPrompt =
    'You are a customer-support routing assistant. ' +
    'Your job is to find the best FAQ match for an incoming support email and judge confidence strictly.\n\n' +
    'Confidence rules:\n' +
    '- "high"  : clear 1-to-1 match; FAQ fully answers the question; no nuance missing.\n' +
    '- "medium": plausible but ambiguous (multiple FAQs could apply, or answer needs caveats).\n' +
    '- "low"   : no good match, off-topic, account-specific, complaint, sales, or human judgment needed.\n\n' +
    'Default to lower confidence when uncertain. ' +
    'A wrong auto-reply is worse than an unnecessary escalation.\n\n' +
    'Respond with ONLY a valid JSON object — no markdown fences, no commentary:\n' +
    '{"index":<integer|null>,"confidence":"high"|"medium"|"low","reasoning":"<one sentence>"}';

  const userPrompt =
    `EMAIL SUBJECT: ${email.subject}\n\n` +
    `EMAIL BODY:\n${email.bodyPlain.slice(0, 4000)}\n\n` +
    `FAQ LIST:\n${faqList}`;

  const message = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 256,
    system: [
      {
        type: 'text',
        text: systemPrompt,
        cache_control: { type: 'ephemeral' },
      },
    ],
    messages: [{ role: 'user', content: userPrompt }],
  });

  const raw = message.content[0].text.trim();
  let result;
  try {
    result = JSON.parse(raw);
  } catch {
    throw new Error(`Claude returned non-JSON: ${raw}`);
  }

  const faq = result.index != null ? (faqs[result.index] ?? null) : null;
  return {
    faq,
    confidence: result.confidence ?? 'low',
    reasoning: result.reasoning ?? '',
  };
}

// ─── paraphrase FAQ answer via Claude ────────────────────────────────────────

async function paraphraseFaqAnswer(faq, firstName) {
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  const salutation = firstName ? `Hi ${firstName},` : 'Hi there,';
  const closingLine =
    "_If this doesn't answer your question, just reply to this email and a human will follow up._";

  const prompt =
    `Rewrite the following FAQ answer as a friendly, conversational customer-support reply. ` +
    (firstName ? `Address the customer as ${firstName}. ` : '') +
    `Do NOT paste the answer verbatim — rewrite it naturally in a support-rep voice. ` +
    `Do NOT add information that isn't in the FAQ answer. ` +
    `Output ONLY the body paragraphs (no greeting line, no subject, no signature). ` +
    `The very last paragraph must be this exact text on its own line:\n${closingLine}\n\n` +
    `FAQ Answer:\n${faq.answer}`;

  const msg = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 1024,
    messages: [{ role: 'user', content: prompt }],
  });

  const body = msg.content[0].text.trim();
  return `${salutation}\n\n${body}`;
}

// ─── Gmail helpers ────────────────────────────────────────────────────────────

function makeGmailClient() {
  const auth = new google.auth.OAuth2(
    process.env.GMAIL_CLIENT_ID,
    process.env.GMAIL_CLIENT_SECRET,
  );
  auth.setCredentials({ refresh_token: process.env.GMAIL_REFRESH_TOKEN });
  return google.gmail({ version: 'v1', auth });
}

async function getOrCreateLabel(gmail, name) {
  const { data } = await gmail.users.labels.list({ userId: 'me' });
  const existing = data.labels?.find((l) => l.name === name);
  if (existing) return existing.id;

  const { data: created } = await gmail.users.labels.create({
    userId: 'me',
    requestBody: {
      name,
      labelListVisibility: 'labelShow',
      messageListVisibility: 'show',
    },
  });
  return created.id;
}

async function addLabels(gmail, messageId, labelNames) {
  const labelIds = await Promise.all(
    labelNames.map((n) => getOrCreateLabel(gmail, n)),
  );
  await gmail.users.messages.modify({
    userId: 'me',
    id: messageId,
    requestBody: { addLabelIds: labelIds },
  });
}

async function getMessageLabelIds(gmail, messageId) {
  const { data } = await gmail.users.messages.get({
    userId: 'me',
    id: messageId,
    format: 'metadata',
    metadataHeaders: ['Subject'],
  });
  return data.labelIds ?? [];
}

// ─── Slack helpers ────────────────────────────────────────────────────────────

async function resolveSlackChannel(slack, envKey, channelName) {
  if (process.env[envKey]) return process.env[envKey];

  const bare = channelName.replace(/^#/, '');
  let cursor;
  do {
    const resp = await slack.conversations.list({
      types: 'public_channel,private_channel',
      limit: 200,
      ...(cursor ? { cursor } : {}),
    });
    const found = resp.channels?.find((c) => c.name === bare);
    if (found) return found.id;
    cursor = resp.response_metadata?.next_cursor;
  } while (cursor);

  throw new Error(`Slack channel "${channelName}" not found`);
}

async function postSlackError(slack, msg) {
  try {
    const id = await resolveSlackChannel(slack, 'SLACK_ERRORS_CHANNEL', ERRORS_CHANNEL);
    await slack.chat.postMessage({
      channel: id,
      text: `🚨 *tech-inquiry-routine error*\n${msg}`,
    });
  } catch {
    // best-effort — don't throw from the error handler
  }
}

// ─── process a single email ───────────────────────────────────────────────────

async function processEmail(email, faqs, gmail, slack) {
  // Idempotency: skip if already labeled
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const { data: labelList } = await gmail.users.labels.list({ userId: 'me' });
    const handledId = labelList.labels?.find((l) => l.name === LABEL_HANDLED)?.id;
    const needsHumanId = labelList.labels?.find((l) => l.name === LABEL_NEEDS_HUMAN)?.id;
    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      return {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'skip',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: 'already processed',
      };
    }
  } catch (e) {
    process.stderr.write(
      `Warning: could not check existing labels for ${email.messageId} — ${e.message}\n`,
    );
  }

  // Guard: don't reply to inbox owner
  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();
  if (inboxOwner && extractEmail(email.from).toLowerCase() === inboxOwner) {
    return {
      messageId: email.messageId,
      triage: 'not-an-inquiry',
      decision: 'drop',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: 'sender is inbox owner (self-email)',
    };
  }

  // Step 3a — safety-net triage
  const fromAddr = extractEmail(email.from);
  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon|notifications?)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(
        `Warning: failed to label ${email.messageId} as handled — ${e.message}\n`,
      );
    }
    return {
      messageId: email.messageId,
      triage: 'not-an-inquiry',
      decision: 'drop',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: 'automated sender (pattern match)',
    };
  }

  // Step 3b — FAQ matching
  const { faq, confidence, reasoning } = await matchFaq(email, faqs);

  // Step 3c — act
  const preview = email.bodyPlain.slice(0, 200);

  if (confidence === 'high') {
    // TEST MODE: post reply preview to Slack instead of sending Gmail reply
    const firstName = extractFirstName(email.from);
    const replyBody = await paraphraseFaqAnswer(faq, firstName);

    try {
      const channelId = await resolveSlackChannel(
        slack,
        'SLACK_TECH_INQUIRIES_CHANNEL',
        TECH_INQUIRIES_CHANNEL,
      );
      await slack.chat.postMessage({
        channel: channelId,
        text: [
          `📧 Tech inquiry (auto-reply ready)`,
          `*From:* ${email.from}`,
          `*Subject:* ${email.subject}`,
          `*Body preview:* ${preview}`,
          `*Reply:*`,
          replyBody,
        ].join('\n'),
      });
    } catch (e) {
      process.stderr.write(
        `Warning: Slack preview post failed for ${email.messageId} — ${e.message}\n`,
      );
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(
        `Warning: failed to label ${email.messageId} as handled — ${e.message}\n`,
      );
    }

    return {
      messageId: email.messageId,
      triage: 'inquiry',
      decision: 'reply',
      confidence: 'high',
      faqId: faq.id,
      faqQuestion: faq.question,
      reasoning,
    };
  } else {
    // medium or low — escalate to Slack
    try {
      const channelId = await resolveSlackChannel(
        slack,
        'SLACK_TECH_INQUIRIES_CHANNEL',
        TECH_INQUIRIES_CHANNEL,
      );
      await slack.chat.postMessage({
        channel: channelId,
        text: [
          `📧 Tech inquiry`,
          `*From:* ${email.from}`,
          `*Subject:* ${email.subject}`,
          `*Body preview:* ${preview}`,
        ].join('\n'),
      });
    } catch (e) {
      process.stderr.write(
        `Warning: Slack escalation failed for ${email.messageId} — ${e.message}\n`,
      );
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(
        `Warning: failed to label ${email.messageId} — ${e.message}\n`,
      );
    }

    return {
      messageId: email.messageId,
      triage: 'inquiry',
      decision: 'escalate',
      confidence,
      faqId: faq?.id ?? null,
      faqQuestion: faq?.question ?? null,
      reasoning,
    };
  }
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, {
    retryConfig: { retries: 0 },
  });

  // Step 1: parse input
  let emails;
  try {
    emails = await parseInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  if (emails.length === 0) {
    jsonLine({ info: 'no inquiries this hour', batch_size: 0, decisions: [] });
    return;
  }

  // Step 2: fetch FAQs once for the whole batch
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase FAQ fetch failed: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  // Step 3: process each email — never abort the batch on a single failure
  const gmail = makeGmailClient();
  const decisions = [];

  for (const email of emails) {
    try {
      const decision = await processEmail(email, faqs, gmail, slack);
      jsonLine(decision);
      decisions.push(decision);
    } catch (e) {
      const errEntry = {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `unhandled error: ${e.message}`,
      };
      process.stderr.write(`Error processing ${email.messageId}: ${e.stack ?? e.message}\n`);
      jsonLine(errEntry);
      decisions.push(errEntry);
    }
  }

  // Step 4: batch summary
  jsonLine({ batch_size: emails.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
