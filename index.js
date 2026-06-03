#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a BATCH of incoming customer-support emails per invocation.
 * Fired once per hour by n8n.
 *
 * Input  – stdin (or argv[2]): a JSON object whose "text" field is a
 *           JSON-stringified array of email payloads:
 *           [{ messageId, threadId, from, subject, bodyPlain }, ...]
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
  /notifications?@/i,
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

  let outer;
  try {
    outer = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // The fire wraps the payload in a "text" field
  const inner = 'text' in outer ? outer.text : raw;
  let emails;
  try {
    emails = typeof inner === 'string' ? JSON.parse(inner) : inner;
  } catch (e) {
    throw new Error(`JSON parse of "text" field failed: ${e.message}`);
  }

  if (!Array.isArray(emails)) {
    throw new Error(`Expected an array of emails, got: ${typeof emails}`);
  }

  return emails.map((email, i) => {
    const { messageId, threadId, from, subject, bodyPlain } = email;
    if (!messageId || !threadId || !from || !subject) {
      throw new Error(
        `Email[${i}] missing required fields (got: ${Object.keys(email).join(', ')})`,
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

// ─── Step 3a: safety-net triage ──────────────────────────────────────────────

async function triageEmail(email) {
  // Fast path: obvious automated sender patterns
  const fromAddr = extractEmail(email.from);
  const isPatternMatch =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon|notifications?)\b/i.test(fromAddr.split('@')[0]);

  if (isPatternMatch) {
    return { isInquiry: false, reasoning: 'matches automated sender pattern' };
  }

  // Slower path: ask Claude for anything that slipped through pattern matching
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  const prompt =
    'You are a customer-support triage assistant. Decide whether this email is a genuine ' +
    'customer support inquiry that a human support agent should handle.\n\n' +
    'NOT an inquiry: bounces, auto-replies, marketing, no-reply senders, calendar invites, ' +
    'system notifications, task management tool updates (ClickUp, Jira, Asana, etc.), ' +
    'project management alerts, automated CRM notifications, subscription confirmations, newsletters.\n\n' +
    'IS an inquiry: a real person asking a question or reporting a problem with a product/service.\n\n' +
    'Respond with ONLY valid JSON, no markdown:\n' +
    '{"is_inquiry":true|false,"reasoning":"<one sentence>"}\n\n' +
    `From: ${email.from}\nSubject: ${email.subject}\nBody:\n${email.bodyPlain.slice(0, 1000)}`;

  const msg = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 128,
    messages: [{ role: 'user', content: prompt }],
  });

  const raw = msg.content[0].text.trim();
  let result;
  try {
    result = JSON.parse(raw);
  } catch {
    // If Claude returns garbage, default to treating as inquiry (safer)
    return { isInquiry: true, reasoning: 'triage parse failed, defaulting to inquiry' };
  }

  return { isInquiry: result.is_inquiry !== false, reasoning: result.reasoning ?? '' };
}

// ─── Step 3b: match FAQ via Claude ───────────────────────────────────────────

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

// ─── Slack helpers ────────────────────────────────────────────────────────────

async function resolveSlackChannel(slack, nameOrEnvKey, channelName) {
  if (process.env[nameOrEnvKey]) return process.env[nameOrEnvKey];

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

async function processEmail(email, faqs, gmail, slack, inboxOwner) {
  // Guard: don't reply to ourselves
  if (inboxOwner && extractEmail(email.from).toLowerCase() === inboxOwner) {
    return {
      messageId: email.messageId,
      triage: 'not-an-inquiry',
      decision: 'drop',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: 'email is from inbox owner (self)',
    };
  }

  // ── 3a: Safety-net triage ─────────────────────────────────────────────────
  let triageResult;
  try {
    triageResult = await triageEmail(email);
  } catch (e) {
    process.stderr.write(`Triage error for ${email.messageId}: ${e.message}\n`);
    // Default to treating as inquiry if triage errors
    triageResult = { isInquiry: true, reasoning: `triage error: ${e.message}` };
  }

  if (!triageResult.isInquiry) {
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
    }
    return {
      messageId: email.messageId,
      triage: 'not-an-inquiry',
      decision: 'drop',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: triageResult.reasoning,
    };
  }

  // ── Idempotency guard ─────────────────────────────────────────────────────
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
        reasoning: 'already processed (label present)',
      };
    }
  } catch (e) {
    process.stderr.write(`Warning: could not check labels for ${email.messageId}: ${e.message}\n`);
  }

  // ── 3b: FAQ matching ──────────────────────────────────────────────────────
  let matchResult;
  try {
    matchResult = await matchFaq(email, faqs);
  } catch (e) {
    await postSlackError(slack, `FAQ matching error for ${email.messageId}: ${e.message}`).catch(() => {});
    return {
      messageId: email.messageId,
      triage: 'inquiry',
      decision: 'error',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: `FAQ matching failed: ${e.message}`,
    };
  }

  const { faq, confidence, reasoning } = matchResult;

  // ── 3c: Act ───────────────────────────────────────────────────────────────
  let channelId;
  try {
    channelId = await resolveSlackChannel(
      slack,
      'SLACK_TECH_INQUIRIES_CHANNEL',
      TECH_INQUIRIES_CHANNEL,
    );
  } catch (e) {
    process.stderr.write(`Could not resolve Slack channel for ${email.messageId}: ${e.message}\n`);
  }

  const preview = email.bodyPlain.slice(0, 200);

  if (confidence === 'high') {
    // TEST MODE: post auto-reply preview to Slack instead of sending email
    let replyBody;
    try {
      const firstName = extractFirstName(email.from);
      replyBody = await paraphraseFaqAnswer(faq, firstName);
    } catch (e) {
      await postSlackError(slack, `Paraphrase error for ${email.messageId}: ${e.message}`).catch(() => {});
      return {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: 'high',
        faqId: faq?.id ?? null,
        faqQuestion: faq?.question ?? null,
        reasoning: `paraphrase failed: ${e.message}`,
      };
    }

    if (channelId) {
      try {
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
        process.stderr.write(`Slack post error for ${email.messageId}: ${e.message}\n`);
      }
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
    }

    return {
      messageId: email.messageId,
      triage: 'inquiry',
      decision: 'reply',
      confidence: 'high',
      faqId: faq?.id ?? null,
      faqQuestion: faq?.question ?? null,
      reasoning,
    };
  } else {
    // medium or low: post simple escalation to Slack (no confidence/FAQ/reasoning fields)
    if (channelId) {
      try {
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
        process.stderr.write(`Slack escalation error for ${email.messageId}: ${e.message}\n`);
      }
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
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

  // ── Step 1: parse input ──────────────────────────────────────────────────
  let emails;
  try {
    emails = await parseInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  if (emails.length === 0) {
    jsonLine({ info: 'no inquiries this hour', batch_size: 0 });
    return;
  }

  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // ── Step 2: fetch FAQs once for the whole batch ──────────────────────────
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  const gmail = makeGmailClient();

  // ── Step 3: process each email, never abort on single failure ────────────
  const decisions = [];

  for (const email of emails) {
    let outcome;
    try {
      outcome = await processEmail(email, faqs, gmail, slack, inboxOwner);
    } catch (e) {
      process.stderr.write(`Unexpected error for ${email.messageId}: ${e.stack ?? e.message}\n`);
      outcome = {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `unexpected error: ${e.message}`,
      };
    }
    jsonLine(outcome);
    decisions.push(outcome);
  }

  // ── Step 4: final batch summary ──────────────────────────────────────────
  jsonLine({ batch_size: emails.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
