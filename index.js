#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a BATCH of incoming customer-support emails per invocation.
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
 *   N8N_REPLY_URL       (n8n webhook for sending replies)
 *   N8N_REPLY_SECRET    (shared secret for X-Callback-Secret header)
 *
 * Optional env vars:
 *   CLAUDE_MODEL                  (default: claude-opus-4-7)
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

  // The fire wraps the batch in a "text" field as a JSON-stringified array
  const inner = 'text' in outer ? outer.text : outer;
  let batch;
  try {
    batch = typeof inner === 'string' ? JSON.parse(inner) : inner;
    // Tolerate a direct array at the top level (e.g. in tests)
    if (!Array.isArray(batch)) {
      batch = Array.isArray(outer) ? outer : [batch];
    }
  } catch (e) {
    throw new Error(`JSON parse of batch failed: ${e.message}`);
  }

  for (const [i, email] of batch.entries()) {
    const { messageId, threadId, from, subject } = email;
    if (!messageId || !threadId || !from || !subject) {
      throw new Error(
        `Email[${i}] missing required fields (got: ${Object.keys(email).join(', ')})`,
      );
    }
    email.bodyPlain = email.bodyPlain ?? '';
  }

  return batch;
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

// ─── Step 3: match FAQ via Claude (prompt-cached FAQ list) ────────────────────

function buildFaqListText(faqs) {
  return faqs
    .map(
      (f, i) =>
        `[${i}] id=${f.id}\n` +
        `Q: ${f.question}\n` +
        `Keywords: ${(f.keywords ?? []).join(', ')}`,
    )
    .join('\n\n');
}

const MATCH_SYSTEM_INSTRUCTIONS =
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

async function matchFaq(client, email, faqs, faqListText) {
  const userPrompt =
    `EMAIL SUBJECT: ${email.subject}\n\n` +
    `EMAIL BODY:\n${email.bodyPlain.slice(0, 4000)}`;

  const message = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 256,
    // FAQ list is the same for every email in the batch — cache it so we pay
    // its token cost only on the first call.
    system: [
      {
        type: 'text',
        text: MATCH_SYSTEM_INSTRUCTIONS,
      },
      {
        type: 'text',
        text: `FAQ LIST:\n${faqListText}`,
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
  // Case-insensitive match to tolerate label name casing inconsistencies
  const existing = data.labels?.find(
    (l) => l.name.toLowerCase() === name.toLowerCase(),
  );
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

// ─── n8n reply callback ───────────────────────────────────────────────────────

async function sendReplyViaCallback({ messageId, threadId, from, subject, replyBody }) {
  const res = await fetch(process.env.N8N_REPLY_URL, {
    method: 'POST',
    headers: {
      'X-Callback-Secret': process.env.N8N_REPLY_SECRET ?? '',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ messageId, threadId, from, subject, replyBody }),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`n8n callback returned ${res.status}: ${body}`);
  }
}

// ─── paraphrase FAQ answer via Claude ────────────────────────────────────────

async function paraphraseFaqAnswer(client, faq, firstName) {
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

async function escalateToSlack(slack, email) {
  const channelId = await resolveSlackChannel(
    slack,
    'SLACK_TECH_INQUIRIES_CHANNEL',
    TECH_INQUIRIES_CHANNEL,
  );

  const preview = email.bodyPlain.slice(0, 200);

  await slack.chat.postMessage({
    channel: channelId,
    text: [
      `📧 Tech inquiry`,
      `*From:* ${email.from}`,
      `*Subject:* ${email.subject}`,
      `*Body preview:* ${preview}`,
    ].join('\n'),
  });
}

// ─── process one email (Step 3) ───────────────────────────────────────────────

async function processEmail(email, { client, faqs, faqListText, gmail, slack, inboxOwner }) {
  const outcome = {
    messageId: email.messageId,
    triage: 'inquiry',
    decision: null,
    confidence: null,
    faqId: null,
    faqQuestion: null,
    reasoning: '',
  };

  // ── 3a: safety-net triage ─────────────────────────────────────────────────
  const fromAddr = extractEmail(email.from);

  if (inboxOwner && fromAddr.toLowerCase() === inboxOwner) {
    outcome.triage = 'not-an-inquiry';
    outcome.decision = 'drop';
    outcome.reasoning = 'self-email from inbox owner';
    jsonLine(outcome);
    return outcome;
  }

  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    outcome.triage = 'not-an-inquiry';
    outcome.decision = 'drop';
    outcome.reasoning = 'automated sender pattern matched';
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      jsonLine({ warning: 'label_failed', messageId: email.messageId, message: e.message });
    }
    jsonLine(outcome);
    return outcome;
  }

  // ── idempotency guard ─────────────────────────────────────────────────────
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const { data: labelList } = await gmail.users.labels.list({ userId: 'me' });
    const handledId = labelList.labels?.find(
      (l) => l.name.toLowerCase() === LABEL_HANDLED,
    )?.id;
    const needsHumanId = labelList.labels?.find(
      (l) => l.name.toLowerCase() === LABEL_NEEDS_HUMAN,
    )?.id;

    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      outcome.decision = 'skip';
      outcome.reasoning = 'already processed';
      jsonLine(outcome);
      return outcome;
    }
  } catch (e) {
    process.stderr.write(
      `Warning: could not check existing labels for ${email.messageId} — ${e.message}\n`,
    );
  }

  // ── 3b: FAQ matching ──────────────────────────────────────────────────────
  let matchResult;
  try {
    matchResult = await matchFaq(client, email, faqs, faqListText);
  } catch (e) {
    outcome.decision = 'error';
    outcome.reasoning = `FAQ matching failed: ${e.message}`;
    jsonLine({ ...outcome, error: 'matching_error' });
    return outcome;
  }

  const { faq, confidence, reasoning } = matchResult;
  outcome.confidence = confidence;
  outcome.faqId = faq?.id ?? null;
  outcome.faqQuestion = faq?.question ?? null;
  outcome.reasoning = reasoning;

  // ── 3c: act ───────────────────────────────────────────────────────────────
  if (confidence === 'high') {
    try {
      const firstName = extractFirstName(email.from);
      const replyBody = await paraphraseFaqAnswer(client, faq, firstName);

      await sendReplyViaCallback({
        messageId: email.messageId,
        threadId: email.threadId,
        from: email.from,
        subject: email.subject,
        replyBody,
      });

      await addLabels(gmail, email.messageId, [LABEL_HANDLED]).catch((e) => {
        jsonLine({ warning: 'label_failed', messageId: email.messageId, message: e.message });
      });

      outcome.decision = 'reply';
    } catch (e) {
      outcome.decision = 'error';
      outcome.reasoning = `Auto-reply failed: ${e.message}`;
      jsonLine({ ...outcome, error: 'reply_error' });
      return outcome;
    }
  } else {
    try {
      await escalateToSlack(slack, email);

      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]).catch((e) => {
        jsonLine({ warning: 'label_failed', messageId: email.messageId, message: e.message });
      });

      outcome.decision = 'escalate';
    } catch (e) {
      outcome.decision = 'error';
      outcome.reasoning = `Escalation failed: ${e.message}`;
      jsonLine({ ...outcome, error: 'escalation_error' });
      return outcome;
    }
  }

  jsonLine(outcome);
  return outcome;
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, {
    retryConfig: { retries: 0 },
  });

  // ── Step 1: parse batch ──────────────────────────────────────────────────
  let batch;
  try {
    batch = await parseInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  if (batch.length === 0) {
    jsonLine({ info: 'no inquiries this hour' });
    return;
  }

  // ── Step 2: fetch FAQs once for the whole batch ──────────────────────────
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  const faqListText = buildFaqListText(faqs);
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
  const gmail = makeGmailClient();
  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // ── Step 3: process each email, never aborting the batch ────────────────
  const decisions = [];
  for (const email of batch) {
    try {
      const outcome = await processEmail(email, {
        client,
        faqs,
        faqListText,
        gmail,
        slack,
        inboxOwner,
      });
      decisions.push(outcome);
    } catch (e) {
      const errOutcome = {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `Unexpected error: ${e.message}`,
      };
      jsonLine({ ...errOutcome, error: 'unexpected_error' });
      decisions.push(errOutcome);
      await postSlackError(slack, `Unexpected error for ${email.messageId}: ${e.message}`);
    }
  }

  // ── Step 4: final batch summary ──────────────────────────────────────────
  jsonLine({ batch_size: batch.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
