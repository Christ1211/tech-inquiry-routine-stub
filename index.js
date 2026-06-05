#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a BATCH of incoming customer-support emails per invocation.
 *
 * Input  – stdin (or argv[2]): JSON whose "text" field is a JSON-stringified
 *           array of email payloads (or the array itself):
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
 *   CLAUDE_MODEL                    (default: claude-opus-4-8)
 *   SLACK_TECH_INQUIRIES_CHANNEL    (channel ID; falls back to name search)
 *   SLACK_ERRORS_CHANNEL            (channel ID; falls back to name search)
 *   N8N_REPLY_URL, N8N_REPLY_SECRET (production variant – swap in when ready)
 */

import { createInterface } from 'readline';
import Anthropic from '@anthropic-ai/sdk';
import { google } from 'googleapis';
import { WebClient as Slack } from '@slack/web-api';

// ─── constants ────────────────────────────────────────────────────────────────

const CLAUDE_MODEL = process.env.CLAUDE_MODEL ?? 'claude-opus-4-8';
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

// ─── Step 1: parse batch input ────────────────────────────────────────────────

async function parseBatchInput() {
  const raw = process.argv[2] != null ? process.argv[2] : await readStdin();

  let outer;
  try {
    outer = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // Accept both a bare array and a {"text": "..."} wrapper from the fire runtime
  let batch;
  if (Array.isArray(outer)) {
    batch = outer;
  } else {
    const inner = typeof outer === 'object' && outer !== null && 'text' in outer
      ? outer.text
      : raw;
    try {
      batch = typeof inner === 'string' ? JSON.parse(inner) : inner;
    } catch (e) {
      throw new Error(`JSON parse of "text" field failed: ${e.message}`);
    }
  }

  if (!Array.isArray(batch)) {
    throw new Error(`Expected a JSON array of emails, got ${typeof batch}`);
  }

  return batch.map((email, i) => {
    const { messageId, threadId, from, subject, bodyPlain } = email;
    if (!messageId || !threadId || !from || !subject) {
      throw new Error(
        `Email at index ${i} missing required fields (got: ${Object.keys(email).join(', ')})`,
      );
    }
    return { messageId, threadId, from, subject, bodyPlain: bodyPlain ?? '' };
  });
}

// ─── Step 2: fetch FAQs from Supabase (once per batch) ───────────────────────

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
    system: [{ type: 'text', text: systemPrompt, cache_control: { type: 'ephemeral' } }],
    messages: [{ role: 'user', content: userPrompt }],
  });

  const text = message.content[0].text.trim();
  let result;
  try {
    result = JSON.parse(text);
  } catch {
    throw new Error(`Claude returned non-JSON: ${text}`);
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

  return `${salutation}\n\n${msg.content[0].text.trim()}`;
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
  const labelIds = await Promise.all(labelNames.map((n) => getOrCreateLabel(gmail, n)));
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
    await slack.chat.postMessage({ channel: id, text: `🚨 *tech-inquiry-routine error*\n${msg}` });
  } catch {
    // best-effort
  }
}

// Post auto-reply preview to Slack (TEST MODE — swap for n8n callback in production)
async function postAutoReplyPreview(slack, { email, replyBody }) {
  const channelId = await resolveSlackChannel(
    slack,
    'SLACK_TECH_INQUIRIES_CHANNEL',
    TECH_INQUIRIES_CHANNEL,
  );
  const preview = email.bodyPlain.slice(0, 200);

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

// ─── process one email ────────────────────────────────────────────────────────

async function processEmail(email, faqs, slack, gmail, inboxOwner, labelCache) {
  const result = {
    messageId: email.messageId,
    triage: 'inquiry',
    decision: null,
    confidence: null,
    faqId: null,
    faqQuestion: null,
    reasoning: '',
  };

  // 3a — Safety-net triage
  const fromAddr = extractEmail(email.from);

  if (inboxOwner && fromAddr.toLowerCase() === inboxOwner.toLowerCase()) {
    result.triage = 'not-an-inquiry';
    result.decision = 'drop';
    result.reasoning = 'email is from the inbox owner';
    jsonLine({ messageId: email.messageId, triage: 'not-an-inquiry', decision: 'drop', reasoning: result.reasoning });
    await addLabels(gmail, email.messageId, [LABEL_HANDLED]).catch((e) =>
      jsonLine({ messageId: email.messageId, warning: 'label_failed', error: e.message }),
    );
    return result;
  }

  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    result.triage = 'not-an-inquiry';
    result.decision = 'drop';
    result.reasoning = 'automated sender pattern detected';
    jsonLine({ messageId: email.messageId, triage: 'not-an-inquiry', decision: 'drop', reasoning: result.reasoning });
    await addLabels(gmail, email.messageId, [LABEL_HANDLED]).catch((e) =>
      jsonLine({ messageId: email.messageId, warning: 'label_failed', error: e.message }),
    );
    return result;
  }

  // Idempotency guard
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const handledId = labelCache.get(LABEL_HANDLED);
    const needsHumanId = labelCache.get(LABEL_NEEDS_HUMAN);
    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      result.decision = 'drop';
      result.reasoning = 'already processed';
      jsonLine({ messageId: email.messageId, decision: 'skip', reason: 'already_labeled' });
      return result;
    }
  } catch (e) {
    process.stderr.write(`Warning: label check failed for ${email.messageId} — ${e.message}\n`);
  }

  // 3b — Match FAQ
  let faq, confidence, reasoning;
  try {
    ({ faq, confidence, reasoning } = await matchFaq(email, faqs));
  } catch (e) {
    jsonLine({ messageId: email.messageId, warning: 'matching_error', error: e.message });
    faq = null;
    confidence = 'low';
    reasoning = `FAQ matching error: ${e.message}`;
  }

  result.confidence = confidence;
  result.faqId = faq?.id ?? null;
  result.faqQuestion = faq?.question ?? null;
  result.reasoning = reasoning;

  // 3c — Act
  if (confidence === 'high') {
    // TEST MODE: post preview to Slack instead of sending the email
    try {
      const firstName = extractFirstName(email.from);
      const replyBody = await paraphraseFaqAnswer(faq, firstName);
      await postAutoReplyPreview(slack, { email, replyBody }).catch((e) =>
        jsonLine({ messageId: email.messageId, warning: 'slack_post_failed', error: e.message }),
      );
    } catch (e) {
      jsonLine({ messageId: email.messageId, warning: 'reply_prep_failed', error: e.message });
    }
    await addLabels(gmail, email.messageId, [LABEL_HANDLED]).catch((e) =>
      jsonLine({ messageId: email.messageId, warning: 'label_failed', error: e.message }),
    );
    result.decision = 'reply';
  } else {
    await escalateToSlack(slack, email).catch((e) =>
      jsonLine({ messageId: email.messageId, warning: 'slack_escalation_failed', error: e.message }),
    );
    await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]).catch((e) =>
      jsonLine({ messageId: email.messageId, warning: 'label_failed', error: e.message }),
    );
    result.decision = 'escalate';
  }

  jsonLine({
    messageId: email.messageId,
    triage: result.triage,
    decision: result.decision,
    confidence: result.confidence,
    faqId: result.faqId,
    faqQuestion: result.faqQuestion,
    reasoning: result.reasoning,
  });

  return result;
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, { retryConfig: { retries: 0 } });

  // Step 1: parse batch
  let batch;
  try {
    batch = await parseBatchInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  if (batch.length === 0) {
    jsonLine({ info: 'no inquiries this hour' });
    return;
  }

  // Step 2: fetch FAQs once
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  // Build Gmail client + pre-fetch label IDs for idempotency checks
  let gmail;
  try {
    gmail = makeGmailClient();
  } catch (e) {
    await postSlackError(slack, `Gmail init error: ${e.message}`);
    process.exit(1);
  }

  const labelCache = new Map();
  try {
    const { data } = await gmail.users.labels.list({ userId: 'me' });
    for (const label of data.labels ?? []) labelCache.set(label.name, label.id);
  } catch (e) {
    process.stderr.write(`Warning: could not pre-fetch labels — ${e.message}\n`);
  }

  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // Step 3: process each email — never abort on a single failure
  const decisions = [];
  for (const email of batch) {
    try {
      const result = await processEmail(email, faqs, slack, gmail, inboxOwner, labelCache);
      decisions.push(result);
    } catch (e) {
      jsonLine({ messageId: email.messageId, error: 'unexpected_error', message: e.message });
      decisions.push({
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'escalate',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `unexpected error: ${e.message}`,
      });
    }
  }

  // Step 4: final batch summary
  jsonLine({ batch_size: batch.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
