#!/usr/bin/env node
/**
 * tech-inquiry-routine (batch edition)
 *
 * Processes a batch of incoming customer-support emails per invocation.
 *
 * Input  – stdin (or argv[2]): a JSON array of email objects, each with:
 *           { messageId, threadId, from, subject, bodyPlain }
 *           OR a wrapper object { text: "<JSON-stringified array>" }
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

// ─── Step 1: parse input ──────────────────────────────────────────────────────

async function parseInput() {
  const raw = process.argv[2] != null ? process.argv[2] : await readStdin();

  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (e) {
    throw new Error(`JSON parse failed: ${e.message}`);
  }

  // Accept a bare array or a { text: "..." } wrapper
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
    throw new Error(
      'Input must be a JSON array or an object with a "text" field containing a JSON array',
    );
  }

  if (!Array.isArray(emails)) {
    throw new Error('Parsed input is not an array');
  }

  return emails;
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

// ─── FAQ list builder ─────────────────────────────────────────────────────────

function buildFaqList(faqs) {
  return faqs
    .map(
      (f, i) =>
        `[${i}] id=${f.id}\n` +
        `Q: ${f.question}\n` +
        `Keywords: ${(f.keywords ?? []).join(', ')}`,
    )
    .join('\n\n');
}

// ─── Step 3b: match FAQ via Claude ───────────────────────────────────────────
// The system prompt embeds the full FAQ list with cache_control so the first
// call in the batch warms the cache and every subsequent call is a cache hit.

async function matchFaq(anthropic, email, faqs, faqList) {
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
    '{"index":<integer|null>,"confidence":"high"|"medium"|"low","reasoning":"<one sentence>"}\n\n' +
    'FAQ LIST:\n' +
    faqList;

  const userPrompt =
    `EMAIL SUBJECT: ${email.subject}\n\n` +
    `EMAIL BODY:\n${email.bodyPlain.slice(0, 4000)}`;

  const message = await anthropic.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 256,
    system: [
      {
        type: 'text',
        text: systemPrompt,
        // Cache the FAQ-laden system prompt so every email after the first is
        // a cache hit, cutting both latency and input-token cost for the batch.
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

async function paraphraseFaqAnswer(anthropic, faq, firstName) {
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

  const msg = await anthropic.messages.create({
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

const _channelCache = {};

async function resolveSlackChannel(slack, envKey, channelName) {
  if (process.env[envKey]) return process.env[envKey];
  if (_channelCache[channelName]) return _channelCache[channelName];

  const bare = channelName.replace(/^#/, '');
  let cursor;
  do {
    const resp = await slack.conversations.list({
      types: 'public_channel,private_channel',
      limit: 200,
      ...(cursor ? { cursor } : {}),
    });
    const found = resp.channels?.find((c) => c.name === bare);
    if (found) {
      _channelCache[channelName] = found.id;
      return found.id;
    }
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

// ─── process a single email (Step 3) ─────────────────────────────────────────

async function processEmail(email, ctx) {
  const { slack, gmail, anthropic, faqs, faqList, inboxOwner, handledLabelId, needsHumanLabelId, techChannelId } = ctx;
  const { messageId, from, subject, bodyPlain } = email;
  const fromAddr = extractEmail(from);
  const preview = bodyPlain.slice(0, 200);

  // Guard: don't reply to ourselves
  if (inboxOwner && fromAddr.toLowerCase() === inboxOwner) {
    const outcome = {
      messageId, triage: 'not-an-inquiry', decision: 'drop',
      confidence: null, faqId: null, faqQuestion: null,
      reasoning: 'sender matches inbox owner, skipped',
    };
    jsonLine(outcome);
    return outcome;
  }

  // Step 3a — Idempotency guard
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, messageId);
    if (
      (handledLabelId && currentLabelIds.includes(handledLabelId)) ||
      (needsHumanLabelId && currentLabelIds.includes(needsHumanLabelId))
    ) {
      const outcome = {
        messageId, triage: 'inquiry', decision: 'drop',
        confidence: null, faqId: null, faqQuestion: null,
        reasoning: 'already processed',
      };
      jsonLine(outcome);
      return outcome;
    }
  } catch (e) {
    process.stderr.write(`Warning [${messageId}]: could not check existing labels — ${e.message}\n`);
  }

  // Step 3a — Safety-net triage
  const isAutomated =
    AUTOMATED_PATTERNS.some((p) => p.test(fromAddr) || p.test(from)) ||
    /^(auto|no[-.]?reply|bounce|daemon)\b/i.test(fromAddr.split('@')[0]);

  if (isAutomated) {
    try {
      await addLabels(gmail, messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: labeling failed — ${e.message}\n`);
    }
    const outcome = {
      messageId, triage: 'not-an-inquiry', decision: 'drop',
      confidence: null, faqId: null, faqQuestion: null,
      reasoning: 'automated sender detected',
    };
    jsonLine(outcome);
    return outcome;
  }

  // Step 3b — Match FAQ
  let matchResult;
  try {
    matchResult = await matchFaq(anthropic, email, faqs, faqList);
  } catch (e) {
    process.stderr.write(`Error [${messageId}]: FAQ matching failed — ${e.message}\n`);
    matchResult = { faq: null, confidence: 'low', reasoning: `FAQ matching error: ${e.message}` };
  }

  const { faq, confidence, reasoning } = matchResult;

  // Step 3c — Act
  if (confidence === 'high') {
    // TEST MODE: compose reply and post preview to Slack instead of sending email
    let replyBody;
    try {
      replyBody = await paraphraseFaqAnswer(anthropic, faq, extractFirstName(from));
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: paraphrase failed — ${e.message}, falling back to escalation\n`);
      // Degrade to escalation
      confidence === 'high'; // kept for reference; fall through to medium/low path below
      try {
        await slack.chat.postMessage({
          channel: techChannelId,
          text: [`📧 Tech inquiry`, `*From:* ${from}`, `*Subject:* ${subject}`, `*Body preview:* ${preview}`].join('\n'),
        });
      } catch (se) {
        process.stderr.write(`Error [${messageId}]: Slack post failed — ${se.message}\n`);
      }
      try {
        await addLabels(gmail, messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
      } catch (le) {
        process.stderr.write(`Error [${messageId}]: labeling failed — ${le.message}\n`);
      }
      const outcome = {
        messageId, triage: 'inquiry', decision: 'escalate',
        confidence: 'high', faqId: faq?.id ?? null, faqQuestion: faq?.question ?? null,
        reasoning: `paraphrase failed, escalated: ${e.message}`,
      };
      jsonLine(outcome);
      return outcome;
    }

    try {
      await slack.chat.postMessage({
        channel: techChannelId,
        text: [
          `📧 Tech inquiry (auto-reply ready)`,
          `*From:* ${from}`,
          `*Subject:* ${subject}`,
          `*Body preview:* ${preview}`,
          `*Reply:*`,
          replyBody,
        ].join('\n'),
      });
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: Slack post failed — ${e.message}\n`);
    }

    try {
      await addLabels(gmail, messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: labeling failed — ${e.message}\n`);
    }

    const outcome = {
      messageId, triage: 'inquiry', decision: 'reply',
      confidence: 'high', faqId: faq?.id ?? null, faqQuestion: faq?.question ?? null,
      reasoning,
    };
    jsonLine(outcome);
    return outcome;

  } else {
    // Medium or low — escalate to Slack (no confidence/FAQ/reasoning in the message)
    try {
      await slack.chat.postMessage({
        channel: techChannelId,
        text: [
          `📧 Tech inquiry`,
          `*From:* ${from}`,
          `*Subject:* ${subject}`,
          `*Body preview:* ${preview}`,
        ].join('\n'),
      });
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: Slack post failed — ${e.message}\n`);
    }

    try {
      await addLabels(gmail, messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Error [${messageId}]: labeling failed — ${e.message}\n`);
    }

    const outcome = {
      messageId, triage: 'inquiry', decision: 'escalate',
      confidence, faqId: faq?.id ?? null, faqQuestion: faq?.question ?? null,
      reasoning,
    };
    jsonLine(outcome);
    return outcome;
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
    jsonLine({ info: 'no inquiries this hour' });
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

  const faqList = buildFaqList(faqs);
  const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
  const gmail = makeGmailClient();
  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();

  // Pre-fetch label IDs for idempotency checks
  let handledLabelId = null;
  let needsHumanLabelId = null;
  try {
    const { data } = await gmail.users.labels.list({ userId: 'me' });
    handledLabelId = data.labels?.find((l) => l.name === LABEL_HANDLED)?.id ?? null;
    needsHumanLabelId = data.labels?.find((l) => l.name === LABEL_NEEDS_HUMAN)?.id ?? null;
  } catch (e) {
    process.stderr.write(`Warning: could not pre-fetch label IDs — ${e.message}\n`);
  }

  // Resolve Slack channel once for the batch
  let techChannelId;
  try {
    techChannelId = await resolveSlackChannel(slack, 'SLACK_TECH_INQUIRIES_CHANNEL', TECH_INQUIRIES_CHANNEL);
  } catch (e) {
    await postSlackError(slack, `Could not resolve Slack channel: ${e.message}`);
    jsonLine({ error: 'slack_channel_error', message: e.message });
    process.exit(1);
  }

  const ctx = { slack, gmail, anthropic, faqs, faqList, inboxOwner, handledLabelId, needsHumanLabelId, techChannelId };

  // Step 3: process each email, never aborting the batch on a single failure
  const decisions = [];
  for (const rawEmail of emails) {
    const { messageId, threadId, from, subject, bodyPlain } = rawEmail;
    if (!messageId || !threadId || !from || !subject) {
      const outcome = {
        messageId: messageId ?? 'unknown', triage: 'inquiry', decision: 'drop',
        confidence: null, faqId: null, faqQuestion: null,
        reasoning: 'missing required fields',
      };
      jsonLine({ error: 'invalid_email', ...outcome });
      decisions.push(outcome);
      continue;
    }

    try {
      const outcome = await processEmail(
        { messageId, threadId, from, subject, bodyPlain: bodyPlain ?? '' },
        ctx,
      );
      decisions.push(outcome);
    } catch (e) {
      process.stderr.write(`Fatal error for ${messageId}: ${e.stack ?? e.message}\n`);
      await postSlackError(slack, `Unhandled error for ${messageId}: ${e.message}`);
      decisions.push({
        messageId, triage: 'inquiry', decision: 'drop',
        confidence: null, faqId: null, faqQuestion: null,
        reasoning: `unhandled error: ${e.message}`,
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
