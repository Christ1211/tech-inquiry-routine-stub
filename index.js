#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes a batch of customer-support emails per invocation (fired hourly).
 *
 * Input  – stdin (or argv[2]): a JSON-stringified array of email objects:
 *           [{ messageId, threadId, from, subject, bodyPlain }, ...]
 *           OR an object with a "text" field containing the above (n8n fire format).
 *
 * Required env vars:
 *   SUPABASE_URL, SUPABASE_KEY
 *   ANTHROPIC_API_KEY
 *   GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN
 *   GMAIL_USER          (inbox owner address – used to block self-replies)
 *   SLACK_BOT_TOKEN
 *
 * Optional env vars:
 *   CLAUDE_MODEL                  (default: claude-sonnet-4-6)
 *   SLACK_TECH_INQUIRIES_CHANNEL  (channel ID; falls back to name search)
 *   SLACK_ERRORS_CHANNEL          (channel ID; falls back to name search)
 *   N8N_REPLY_URL, N8N_REPLY_SECRET  (production reply callback – unused in TEST MODE)
 */

import { createInterface } from 'readline';
import Anthropic from '@anthropic-ai/sdk';
import { google } from 'googleapis';
import { WebClient as Slack } from '@slack/web-api';

// ─── constants ────────────────────────────────────────────────────────────────

const CLAUDE_MODEL = process.env.CLAUDE_MODEL ?? 'claude-sonnet-4-6';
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

// Local-part prefixes that signal automated senders
const AUTOMATED_LOCAL_RE =
  /^(auto|no[-.]?reply|bounce|daemon|notification[s]?|updates?|alert[s]?|do[-.]?not[-.]?reply)/i;

// Domains that only send system/task-management notifications
const NOTIFICATION_DOMAINS = [
  'tasks.clickup.com',
  'notifications.github.com',
  'replies.github.com',
  'mail.asana.com',
  'mail.monday.com',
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

function isAutomatedSender(from) {
  const addr = extractEmail(from);
  const atIdx = addr.indexOf('@');
  const local = atIdx >= 0 ? addr.slice(0, atIdx) : addr;
  const domain = atIdx >= 0 ? addr.slice(atIdx + 1) : '';

  if (AUTOMATED_PATTERNS.some((p) => p.test(addr) || p.test(from))) return true;
  if (AUTOMATED_LOCAL_RE.test(local)) return true;
  if (NOTIFICATION_DOMAINS.some((d) => domain === d || domain.endsWith('.' + d))) return true;
  return false;
}

// ─── Step 1: parse input ──────────────────────────────────────────────────────

async function parseInput() {
  const raw = process.argv[2] != null ? process.argv[2] : await readStdin();

  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // Support bare array or n8n fire wrapper { text: "..." }
  let emails;
  if (Array.isArray(parsed)) {
    emails = parsed;
  } else if (parsed && typeof parsed.text === 'string') {
    try {
      emails = JSON.parse(parsed.text);
    } catch (e) {
      throw new Error(`JSON parse of "text" field failed: ${e.message}`);
    }
  } else {
    throw new Error('Input must be a JSON array or an object with a "text" field containing one');
  }

  if (!Array.isArray(emails)) {
    throw new Error('Parsed input is not an array');
  }

  return emails.map((e, i) => {
    if (!e.messageId || !e.threadId || !e.from || !e.subject) {
      throw new Error(
        `Email at index ${i} is missing required fields (got: ${Object.keys(e).join(', ')})`,
      );
    }
    return {
      messageId: e.messageId,
      threadId: e.threadId,
      from: e.from,
      subject: e.subject,
      bodyPlain: e.bodyPlain ?? '',
    };
  });
}

// ─── Step 2: fetch FAQs from Supabase (once for the whole batch) ──────────────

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
    await slack.chat.postMessage({
      channel: id,
      text: `🚨 *tech-inquiry-routine error*\n${msg}`,
    });
  } catch {
    // best-effort — never throw from the error path
  }
}

// ─── process one email (Step 3) ───────────────────────────────────────────────

async function processEmail(email, faqs, gmail, slack, inboxOwner) {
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
  const fromAddr = extractEmail(email.from);
  if (inboxOwner && fromAddr.toLowerCase() === inboxOwner.toLowerCase()) {
    outcome.triage = 'not-an-inquiry';
    outcome.decision = 'drop';
    outcome.reasoning = 'self-email from inbox owner';
    jsonLine(outcome);
    return outcome;
  }

  // Step 3a: safety-net triage — automated / non-inquiry senders
  if (isAutomatedSender(email.from)) {
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
    }
    outcome.triage = 'not-an-inquiry';
    outcome.decision = 'drop';
    outcome.reasoning = 'automated sender / system notification — labeled and dropped';
    jsonLine(outcome);
    return outcome;
  }

  // Idempotency guard — skip if already labeled
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const { data: labelList } = await gmail.users.labels.list({ userId: 'me' });
    const handledId = labelList.labels?.find((l) => l.name === LABEL_HANDLED)?.id;
    const needsHumanId = labelList.labels?.find((l) => l.name === LABEL_NEEDS_HUMAN)?.id;

    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      outcome.decision = 'drop';
      outcome.reasoning = 'already processed (label present)';
      jsonLine(outcome);
      return outcome;
    }
  } catch (e) {
    process.stderr.write(`Warning: could not check existing labels — ${e.message}\n`);
  }

  // Step 3b: match FAQ via Claude
  let matchResult;
  try {
    matchResult = await matchFaq(email, faqs);
  } catch (e) {
    process.stderr.write(`FAQ matching error for ${email.messageId}: ${e.message}\n`);
    matchResult = {
      faq: null,
      confidence: 'low',
      reasoning: `FAQ matching failed: ${e.message}`,
    };
  }

  const { faq, confidence, reasoning } = matchResult;
  outcome.confidence = confidence;
  outcome.faqId = faq?.id ?? null;
  outcome.faqQuestion = faq?.question ?? null;
  outcome.reasoning = reasoning;

  // Step 3c: act on decision
  const channelId = await resolveSlackChannel(
    slack,
    'SLACK_TECH_INQUIRIES_CHANNEL',
    TECH_INQUIRIES_CHANNEL,
  );
  const preview = email.bodyPlain.slice(0, 200);

  if (confidence === 'high') {
    // TEST MODE: post auto-reply preview to Slack instead of sending email
    let slackOk = false;
    try {
      const firstName = extractFirstName(email.from);
      const replyBody = await paraphraseFaqAnswer(faq, firstName);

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
      slackOk = true;
    } catch (e) {
      process.stderr.write(`Slack post error for ${email.messageId}: ${e.message}\n`);
    }

    if (!slackOk) {
      // Log error for this email and continue — don't abort the batch
      process.stderr.write(`Continuing after Slack failure for ${email.messageId}\n`);
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
    }

    outcome.decision = 'reply';
  } else {
    // medium or low: escalate to Slack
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
      process.stderr.write(`Slack post error for ${email.messageId}: ${e.message}\n`);
    }

    try {
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Label error for ${email.messageId}: ${e.message}\n`);
    }

    outcome.decision = 'escalate';
  }

  jsonLine(outcome);
  return outcome;
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, { retryConfig: { retries: 0 } });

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
    jsonLine({ info: 'no inquiries this hour', batch_size: 0 });
    return;
  }

  // Step 2: fetch FAQs once for the whole batch
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  const gmail = makeGmailClient();
  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // Step 3: process each email — never abort the whole batch on a single failure
  const decisions = [];
  for (const email of emails) {
    try {
      const outcome = await processEmail(email, faqs, gmail, slack, inboxOwner);
      decisions.push(outcome);
    } catch (e) {
      process.stderr.write(
        `Unexpected error for ${email.messageId}: ${e.stack ?? e.message}\n`,
      );
      decisions.push({
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'error',
        confidence: null,
        faqId: null,
        faqQuestion: null,
        reasoning: `Unexpected error: ${e.message}`,
      });
    }
  }

  // Step 4: final batch summary
  jsonLine({ batch_size: emails.length, decisions });
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
