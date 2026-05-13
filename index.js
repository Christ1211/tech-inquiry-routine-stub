#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a BATCH of customer-support emails per invocation (fired hourly).
 *
 * Input  – stdin (or argv[2]): a JSON object whose "text" field is a
 *           JSON-stringified ARRAY of email payloads:
 *           [{ messageId, threadId, from, subject, bodyPlain }, ...]
 *
 * Required env vars:
 *   SUPABASE_URL, SUPABASE_KEY
 *   ANTHROPIC_API_KEY
 *   GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN
 *   GMAIL_USER          (inbox owner address – used to block self-replies)
 *   SLACK_BOT_TOKEN
 *   N8N_REPLY_URL       (n8n callback endpoint for sending replies)
 *   N8N_REPLY_SECRET    (shared secret for X-Callback-Secret header)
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

// ─── Step 1: parse batch input ────────────────────────────────────────────────

async function parseInput() {
  const raw = process.argv[2] != null ? process.argv[2] : await readStdin();

  let outer;
  try {
    outer = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  const inner = 'text' in outer ? outer.text : raw;
  let batch;
  try {
    batch = typeof inner === 'string' ? JSON.parse(inner) : inner;
  } catch (e) {
    throw new Error(`JSON parse of "text" field failed: ${e.message}`);
  }

  if (!Array.isArray(batch)) {
    throw new Error(`Expected an array of emails, got: ${typeof batch}`);
  }

  return batch.map((email, i) => {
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

// ─── Step 3: match FAQ via Claude (cached system blocks) ─────────────────────

// Cached once per process — the routing instructions never change.
const ROUTING_SYSTEM_PROMPT =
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

function buildFaqBlock(faqs) {
  return faqs
    .map(
      (f, i) =>
        `[${i}] id=${f.id}\n` +
        `Q: ${f.question}\n` +
        `Keywords: ${(f.keywords ?? []).join(', ')}`,
    )
    .join('\n\n');
}

// Both system blocks carry cache_control so Anthropic caches them across all
// emails in the batch — only the per-email user message changes each call.
async function matchFaq(client, email, faqs, faqBlock) {
  const userPrompt =
    `EMAIL SUBJECT: ${email.subject}\n\n` +
    `EMAIL BODY:\n${email.bodyPlain.slice(0, 4000)}`;

  const message = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 256,
    system: [
      {
        type: 'text',
        text: ROUTING_SYSTEM_PROMPT,
        cache_control: { type: 'ephemeral' },
      },
      {
        type: 'text',
        text: `FAQ LIST:\n${faqBlock}`,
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
  const labelIds = await Promise.all(labelNames.map((n) => getOrCreateLabel(gmail, n)));
  await gmail.users.messages.modify({
    userId: 'me',
    id: messageId,
    requestBody: { addLabelIds: labelIds },
  });
}

// Returns a name→id map for all labels in the inbox.
async function getLabelMap(gmail) {
  const { data } = await gmail.users.labels.list({ userId: 'me' });
  const map = {};
  for (const l of data.labels ?? []) map[l.name] = l.id;
  return map;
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
      'X-Callback-Secret': process.env.N8N_REPLY_SECRET,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ messageId, threadId, from, subject, replyBody }),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`n8n callback returned ${res.status}: ${text}`);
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

// Posts in the exact format required by the spec (no confidence/FAQ/reasoning).
async function escalateToSlack(slack, channelId, email) {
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

async function processEmail(
  email,
  { client, faqs, faqBlock, gmail, slack, techChannelId, inboxOwner, labelMap },
) {
  const outcome = {
    messageId: email.messageId,
    triage: 'inquiry',
    decision: null,
    confidence: null,
    faqId: null,
    faqQuestion: null,
    reasoning: '',
  };

  // Guard: don't reply to ourselves
  if (inboxOwner && extractEmail(email.from).toLowerCase() === inboxOwner) {
    outcome.decision = 'drop';
    outcome.reasoning = 'self-email';
    jsonLine(outcome);
    return outcome;
  }

  // ── 3a: Safety-net triage ────────────────────────────────────────────────
  const fromAddr = extractEmail(email.from);
  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    outcome.triage = 'not-an-inquiry';
    outcome.decision = 'drop';
    outcome.reasoning = 'automated sender (bounce/no-reply/OOO)';
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Warning[${email.messageId}]: label failed — ${e.message}\n`);
    }
    jsonLine(outcome);
    return outcome;
  }

  // Idempotency guard: skip if already labeled
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const handledId = labelMap[LABEL_HANDLED];
    const needsHumanId = labelMap[LABEL_NEEDS_HUMAN];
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
    process.stderr.write(`Warning[${email.messageId}]: could not check labels — ${e.message}\n`);
  }

  // ── 3b: Match FAQ ────────────────────────────────────────────────────────
  let faq, confidence, reasoning;
  try {
    ({ faq, confidence, reasoning } = await matchFaq(client, email, faqs, faqBlock));
  } catch (e) {
    outcome.decision = 'error';
    outcome.reasoning = `FAQ matching failed: ${e.message}`;
    jsonLine({ ...outcome, error: e.message });
    return outcome;
  }

  outcome.confidence = confidence;
  outcome.faqId = faq?.id ?? null;
  outcome.faqQuestion = faq?.question ?? null;
  outcome.reasoning = reasoning;

  // ── 3c: Act ──────────────────────────────────────────────────────────────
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
    } catch (e) {
      outcome.decision = 'error';
      outcome.reasoning = `Reply failed: ${e.message}`;
      jsonLine({ ...outcome, error: e.message });
      return outcome;
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Warning[${email.messageId}]: label failed — ${e.message}\n`);
    }

    outcome.decision = 'reply';
  } else {
    try {
      await escalateToSlack(slack, techChannelId, email);
    } catch (e) {
      outcome.decision = 'error';
      outcome.reasoning = `Slack escalation failed: ${e.message}`;
      jsonLine({ ...outcome, error: e.message });
      return outcome;
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Warning[${email.messageId}]: label failed — ${e.message}\n`);
    }

    outcome.decision = 'escalate';
  }

  jsonLine(outcome);
  return outcome;
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, {
    retryConfig: { retries: 0 },
  });

  // ── Step 1: parse batch input ────────────────────────────────────────────
  let batch;
  try {
    batch = await parseInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  if (batch.length === 0) {
    jsonLine({ info: 'no inquiries this hour', batch_size: 0 });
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

  const faqBlock = buildFaqBlock(faqs);
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  // ── Set up shared resources once ────────────────────────────────────────
  let gmail;
  try {
    gmail = makeGmailClient();
  } catch (e) {
    await postSlackError(slack, `Gmail init error: ${e.message}`);
    process.exit(1);
  }

  let labelMap = {};
  try {
    labelMap = await getLabelMap(gmail);
  } catch (e) {
    process.stderr.write(`Warning: could not fetch label map — ${e.message}\n`);
  }

  let techChannelId;
  try {
    techChannelId = await resolveSlackChannel(
      slack,
      'SLACK_TECH_INQUIRIES_CHANNEL',
      TECH_INQUIRIES_CHANNEL,
    );
  } catch (e) {
    await postSlackError(slack, `Could not resolve tech-inquiries channel: ${e.message}`);
    process.exit(1);
  }

  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // ── Step 3: process each email, continue on per-email errors ────────────
  const decisions = [];
  for (const email of batch) {
    try {
      const outcome = await processEmail(email, {
        client,
        faqs,
        faqBlock,
        gmail,
        slack,
        techChannelId,
        inboxOwner,
        labelMap,
      });
      decisions.push(outcome);
    } catch (e) {
      const errorOutcome = {
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `Unexpected error: ${e.message}`,
      };
      jsonLine({ ...errorOutcome, error: e.message });
      decisions.push(errorOutcome);
    }
  }

  // ── Step 4: final batch summary ──────────────────────────────────────────
  jsonLine({ batch_size: batch.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
