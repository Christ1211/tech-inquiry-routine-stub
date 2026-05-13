#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a BATCH of incoming customer-support emails per invocation.
 *
 * Input  – stdin (or argv[2]): a JSON array of email objects, or a JSON
 *           object with a "text" field containing the JSON-stringified array.
 *           Each email: { messageId, threadId, from, subject, bodyPlain }
 *
 * Required env vars:
 *   SUPABASE_URL, SUPABASE_KEY
 *   ANTHROPIC_API_KEY
 *   GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN
 *   GMAIL_USER          (inbox owner address – used to block self-replies)
 *   SLACK_BOT_TOKEN
 *   N8N_REPLY_URL       (callback URL for sending auto-replies)
 *   N8N_REPLY_SECRET    (X-Callback-Secret header value)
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
  // Handle both `Name <email>` and `"Name" <email>` formats
  const m = from.match(/^\s*"?([A-Za-z][^\s<,"]*)/);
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

  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // Unwrap "text" field if present (n8n fire wraps payload in { text: "..." })
  let batch = parsed;
  if (!Array.isArray(parsed) && typeof parsed === 'object' && 'text' in parsed) {
    try {
      batch = typeof parsed.text === 'string' ? JSON.parse(parsed.text) : parsed.text;
    } catch (e) {
      throw new Error(`JSON parse of "text" field failed: ${e.message}`);
    }
  }

  if (!Array.isArray(batch)) {
    throw new Error(`Expected a JSON array of emails, got: ${typeof batch}`);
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

// ─── Build cached system prompt with FAQ list (reused across the batch) ───────

function buildFaqSystemMessages(faqs) {
  const faqList = faqs
    .map(
      (f, i) =>
        `[${i}] id=${f.id}\n` +
        `Q: ${f.question}\n` +
        `Keywords: ${(f.keywords ?? []).join(', ')}`,
    )
    .join('\n\n');

  const systemText =
    'You are a customer-support routing assistant. ' +
    'Your job is to find the best FAQ match for an incoming support email and judge confidence strictly.\n\n' +
    'Confidence rules:\n' +
    '- "high"  : clear 1-to-1 match; FAQ fully answers the question; no nuance missing.\n' +
    '- "medium": plausible but ambiguous (multiple FAQs could apply, or answer needs caveats).\n' +
    '- "low"   : no good match, off-topic, account-specific, complaint, sales, or human judgment needed.\n\n' +
    'Default to lower confidence when uncertain. ' +
    'A wrong auto-reply is worse than an unnecessary escalation.\n\n' +
    'Respond with ONLY a valid JSON object — no markdown fences, no commentary:\n' +
    '{"index":<integer|null>,"confidence":"high"|"medium"|"low","reasoning":"<one sentence>"}\n\n' +
    `FAQ LIST:\n${faqList}`;

  return [{ type: 'text', text: systemText, cache_control: { type: 'ephemeral' } }];
}

// ─── Step 3: match FAQ via Claude ────────────────────────────────────────────

async function matchFaq(client, email, faqs, faqSystemMessages) {
  const userPrompt =
    `EMAIL SUBJECT: ${email.subject}\n\n` +
    `EMAIL BODY:\n${email.bodyPlain.slice(0, 4000)}`;

  const message = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 256,
    system: faqSystemMessages,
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

// ─── N8N reply callback ───────────────────────────────────────────────────────

async function sendReplyViaCallback(email, replyBody) {
  const payload = {
    messageId: email.messageId,
    threadId: email.threadId,
    from: email.from,
    subject: email.subject,
    bodyPlainPreview: email.bodyPlain.slice(0, 200),
    replyBody,
  };

  const res = await fetch(process.env.N8N_REPLY_URL, {
    method: 'POST',
    headers: {
      'X-Callback-Secret': process.env.N8N_REPLY_SECRET ?? '',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`N8N callback returned ${res.status}: ${body}`);
  }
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
    // best-effort
  }
}

async function escalateToSlack(slack, email) {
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
      `*Body preview:* ${email.bodyPlain.slice(0, 200)}`,
    ].join('\n'),
  });
}

// ─── process one email (errors are caught and logged; batch continues) ────────

async function processEmail(email, { anthropic, gmail, slack, faqs, faqSystemMessages, inboxOwner }) {
  const result = {
    messageId: email.messageId,
    triage: 'inquiry',
    decision: null,
    confidence: null,
    faqId: null,
    faqQuestion: null,
    reasoning: '',
  };

  const fromAddr = extractEmail(email.from);

  // ── 3a: safety-net triage ─────────────────────────────────────────────────

  if (inboxOwner && fromAddr.toLowerCase() === inboxOwner.toLowerCase()) {
    result.triage = 'not-an-inquiry';
    result.decision = 'drop';
    result.reasoning = 'sender is the inbox owner (self-reply guard)';
    try { await addLabels(gmail, email.messageId, [LABEL_HANDLED]); } catch (e) {
      jsonLine({ warning: `label failed for ${email.messageId}: ${e.message}` });
    }
    jsonLine(result);
    return result;
  }

  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(email.from)) ||
    /^(auto|no[-.]?reply|bounce|daemon)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    result.triage = 'not-an-inquiry';
    result.decision = 'drop';
    result.reasoning = 'automated sender pattern detected';
    try { await addLabels(gmail, email.messageId, [LABEL_HANDLED]); } catch (e) {
      jsonLine({ warning: `label failed for ${email.messageId}: ${e.message}` });
    }
    jsonLine(result);
    return result;
  }

  // ── idempotency guard ─────────────────────────────────────────────────────

  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const { data: labelList } = await gmail.users.labels.list({ userId: 'me' });
    const handledId = labelList.labels?.find((l) => l.name === LABEL_HANDLED)?.id;
    const needsHumanId = labelList.labels?.find((l) => l.name === LABEL_NEEDS_HUMAN)?.id;

    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      result.decision = 'skip';
      result.reasoning = 'already processed (label present)';
      jsonLine(result);
      return result;
    }
  } catch (e) {
    process.stderr.write(`Warning: could not check labels for ${email.messageId} — ${e.message}\n`);
  }

  // ── 3b: match FAQ ─────────────────────────────────────────────────────────

  let matchResult;
  try {
    matchResult = await matchFaq(anthropic, email, faqs, faqSystemMessages);
  } catch (e) {
    result.decision = 'error';
    result.reasoning = `FAQ matching error: ${e.message}`;
    jsonLine({ warning: result.reasoning, messageId: email.messageId });
    jsonLine(result);
    return result;
  }

  const { faq, confidence, reasoning } = matchResult;
  result.confidence = confidence;
  result.faqId = faq?.id ?? null;
  result.faqQuestion = faq?.question ?? null;
  result.reasoning = reasoning;

  // ── 3c: act ───────────────────────────────────────────────────────────────

  if (confidence === 'high') {
    try {
      const firstName = extractFirstName(email.from);
      const replyBody = await paraphraseFaqAnswer(anthropic, faq, firstName);

      await sendReplyViaCallback(email, replyBody);

      try {
        await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
      } catch (e) {
        jsonLine({ warning: `label failed for ${email.messageId}: ${e.message}` });
      }

      result.decision = 'reply';
    } catch (e) {
      jsonLine({ warning: `reply failed for ${email.messageId}: ${e.message}` });
      result.decision = 'error';
      result.reasoning = `auto-reply failed: ${e.message}`;
    }
  } else {
    try {
      await escalateToSlack(slack, email);
    } catch (e) {
      jsonLine({ warning: `Slack escalation failed for ${email.messageId}: ${e.message}` });
    }
    try {
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      jsonLine({ warning: `label failed for ${email.messageId}: ${e.message}` });
    }
    result.decision = 'escalate';
  }

  // ── 3d: per-email log ─────────────────────────────────────────────────────
  jsonLine(result);
  return result;
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, { retryConfig: { retries: 0 } });

  // ── Step 1: parse batch input ─────────────────────────────────────────────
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

  // ── Step 2: fetch FAQs once for the whole batch ───────────────────────────
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  const faqSystemMessages = buildFaqSystemMessages(faqs);
  const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  let gmail;
  try {
    gmail = makeGmailClient();
  } catch (e) {
    await postSlackError(slack, `Gmail init error: ${e.message}`);
    jsonLine({ error: 'gmail_init_error', message: e.message });
    process.exit(1);
  }

  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // ── Step 3: process each email sequentially ───────────────────────────────
  const decisions = [];
  for (const email of batch) {
    try {
      const result = await processEmail(email, {
        anthropic,
        gmail,
        slack,
        faqs,
        faqSystemMessages,
        inboxOwner,
      });
      decisions.push(result);
    } catch (e) {
      const errResult = {
        messageId: email.messageId ?? 'unknown',
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `unhandled error: ${e.message}`,
      };
      jsonLine({ warning: `unhandled error for ${email.messageId}: ${e.message}` });
      decisions.push(errResult);
    }
  }

  // ── Step 4: final batch summary ───────────────────────────────────────────
  jsonLine({ batch_size: batch.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
