#!/usr/bin/env node
/**
 * tech-inquiry-routine
 *
 * Processes one incoming customer-support email per invocation.
 *
 * Input  – stdin (or argv[2]): a JSON object whose "text" field is a
 *           JSON-stringified email payload:
 *           { messageId, threadId, from, subject, bodyPlain }
 *
 * Required env vars:
 *   SUPABASE_URL, SUPABASE_KEY
 *   ANTHROPIC_API_KEY
 *   GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN
 *   GMAIL_USER          (inbox owner address – used to block self-replies)
 *   SLACK_BOT_TOKEN
 *   N8N_REPLY_URL       (n8n callback webhook for sending replies)
 *   N8N_REPLY_SECRET    (secret for the X-Callback-Secret header)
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

  // The fire wraps the email payload in a "text" field
  const inner = 'text' in outer ? outer.text : raw;
  let email;
  try {
    email = typeof inner === 'string' ? JSON.parse(inner) : inner;
  } catch (e) {
    throw new Error(`JSON parse of "text" field failed: ${e.message}`);
  }

  const { messageId, threadId, from, subject, bodyPlain } = email;
  if (!messageId || !threadId || !from || !subject) {
    throw new Error(
      `Missing required fields in email object (got: ${Object.keys(email).join(', ')})`,
    );
  }

  return { messageId, threadId, from, subject, bodyPlain: bodyPlain ?? '' };
}

// ─── Step 2: triage ───────────────────────────────────────────────────────────

async function triageEmail(email) {
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  const systemPrompt =
    'You are a customer-support triage assistant. Decide whether an incoming email is a ' +
    'real customer support inquiry or not.\n\n' +
    'Classify as "not-an-inquiry" when the email is any of:\n' +
    '- An automated bounce, delivery failure, or DSN notification\n' +
    '- An out-of-office or vacation auto-reply\n' +
    '- From a no-reply/noreply/donotreply/mailer-daemon/notifications address\n' +
    '- Marketing, newsletter, promotional, or cold sales outreach\n' +
    '- A calendar invite, meeting RSVP, or scheduling-assistant email (Calendly, etc.)\n' +
    '- A system notification from a SaaS tool (CI builds, task managers like ClickUp/Jira/Asana, ' +
    'monitoring alerts, GitHub notifications, Slack digests, etc.)\n' +
    '- Spam, phishing, or suspicious unsolicited mail\n' +
    '- Personal correspondence unrelated to the product\n' +
    '- A "thanks" or acknowledgement reply with no new question\n' +
    '- A pure forward with no question added by the sender\n\n' +
    'Classify as "inquiry" when the customer is asking a question, reporting a bug, ' +
    'requesting help with login/integrations/features, reporting an outage or security concern, ' +
    'or following up on a previous unanswered question.\n\n' +
    'When uncertain, lean toward "inquiry" — silently dropping a real customer email is much ' +
    'worse than a human reviewing a non-inquiry.\n\n' +
    'Respond with ONLY a valid JSON object — no markdown fences, no commentary:\n' +
    '{"triage":"inquiry"|"not-an-inquiry","reasoning":"<one sentence>"}';

  const userPrompt =
    `From: ${email.from}\n` +
    `Subject: ${email.subject}\n\n` +
    `Body:\n${email.bodyPlain.slice(0, 2000)}`;

  const message = await client.messages.create({
    model: CLAUDE_MODEL,
    max_tokens: 128,
    system: [{ type: 'text', text: systemPrompt, cache_control: { type: 'ephemeral' } }],
    messages: [{ role: 'user', content: userPrompt }],
  });

  const raw = message.content[0].text.trim();
  let result;
  try {
    result = JSON.parse(raw);
  } catch {
    // Non-parseable response: safer to treat as inquiry than to drop silently
    return { triage: 'inquiry', reasoning: 'Triage classification unavailable; defaulting to inquiry' };
  }

  return {
    triage: result.triage === 'not-an-inquiry' ? 'not-an-inquiry' : 'inquiry',
    reasoning: result.reasoning ?? '',
  };
}

// ─── Step 3: fetch FAQs from Supabase ────────────────────────────────────────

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

// ─── Step 4: match FAQ via Claude ────────────────────────────────────────────

async function matchFaq(email, faqs) {
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  // Build a compact list so it fits in the context window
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

// ─── n8n reply webhook ────────────────────────────────────────────────────────

async function sendReplyViaN8n({ messageId, threadId, from, subject, replyBody }) {
  const url = process.env.N8N_REPLY_URL;
  if (!url) throw new Error('N8N_REPLY_URL env var is not set');

  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'X-Callback-Secret': process.env.N8N_REPLY_SECRET ?? '',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ messageId, threadId, from, subject, replyBody }),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`n8n reply webhook returned ${res.status}: ${body}`);
  }
}

// ─── paraphrase FAQ answer via Claude ────────────────────────────────────────

async function paraphraseFaqAnswer(faq, firstName) {
  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  const salutation = firstName ? `Hi ${firstName},` : 'Hi there,';
  const closingLine =
    '_If this doesn\'t answer your question, just reply to this email and a human will follow up._';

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
    const id = await resolveSlackChannel(
      slack,
      'SLACK_ERRORS_CHANNEL',
      ERRORS_CHANNEL,
    );
    await slack.chat.postMessage({
      channel: id,
      text: `🚨 *tech-inquiry-routine error*\n${msg}`,
    });
  } catch {
    // best-effort — don't throw from the error handler
  }
}

async function escalateToSlack(slack, { email, confidence, faq, reasoning }) {
  const channelId = await resolveSlackChannel(
    slack,
    'SLACK_TECH_INQUIRIES_CHANNEL',
    TECH_INQUIRIES_CHANNEL,
  );

  const bestGuess = faq ? `${faq.question} (id: ${faq.id})` : 'no good match';
  const preview = email.bodyPlain.slice(0, 200);

  await slack.chat.postMessage({
    channel: channelId,
    text: [
      `📧 *New tech inquiry — needs human*`,
      `*From:* ${email.from}`,
      `*Subject:* ${email.subject}`,
      `*Confidence:* ${confidence}`,
      `*Best-guess FAQ:* ${bestGuess}`,
      `*Reasoning:* ${reasoning}`,
      `*Body preview:* ${preview}`,
    ].join('\n'),
  });
}

// ─── main ─────────────────────────────────────────────────────────────────────

async function main() {
  // retries: 0 — Slack errors must not stall the process; we handle them ourselves
  const slack = new Slack(process.env.SLACK_BOT_TOKEN, {
    retryConfig: { retries: 0 },
  });

  // ── Step 1: parse input ──────────────────────────────────────────────────
  let email;
  try {
    email = await parseInput();
  } catch (e) {
    await postSlackError(slack, `Parse error: ${e.message}`);
    jsonLine({ error: 'parse_error', message: e.message });
    process.exit(1);
  }

  // Guard: don't reply to ourselves
  const inboxOwner = (process.env.GMAIL_USER ?? '').toLowerCase();
  if (inboxOwner && extractEmail(email.from).toLowerCase() === inboxOwner) {
    jsonLine({ messageId: email.messageId, decision: 'skip', reason: 'self_email' });
    return;
  }

  // ── Step 2: triage ───────────────────────────────────────────────────────
  let triageResult;
  try {
    triageResult = await triageEmail(email);
  } catch (e) {
    await postSlackError(slack, `Triage error: ${e.message}`);
    jsonLine({ error: 'triage_error', message: e.message });
    process.exit(1);
  }

  // Gmail client (needed for labeling in both triage outcomes)
  let gmail;
  try {
    gmail = makeGmailClient();
  } catch (e) {
    await postSlackError(slack, `Gmail init error: ${e.message}`);
    process.exit(1);
  }

  if (triageResult.triage === 'not-an-inquiry') {
    // Label and drop silently — no Slack message, no reply, no FAQ lookup
    try {
      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);
    } catch (e) {
      process.stderr.write(`Warning: could not add label — ${e.message}\n`);
    }
    jsonLine({
      messageId: email.messageId,
      triage: 'not-an-inquiry',
      decision: 'drop',
      confidence: null,
      faqId: null,
      faqQuestion: null,
      reasoning: triageResult.reasoning,
    });
    return;
  }

  // ── Step 3: fetch FAQs ───────────────────────────────────────────────────
  let faqs;
  try {
    faqs = await fetchFaqs();
  } catch (e) {
    await postSlackError(slack, `Supabase error: ${e.message}`);
    jsonLine({ error: 'supabase_error', message: e.message });
    process.exit(1);
  }

  // ── Step 4: match FAQ ────────────────────────────────────────────────────
  let matchResult;
  try {
    matchResult = await matchFaq(email, faqs);
  } catch (e) {
    await postSlackError(slack, `FAQ matching error: ${e.message}`);
    jsonLine({ error: 'matching_error', message: e.message });
    process.exit(1);
  }

  const { faq, confidence, reasoning } = matchResult;

  // ── Idempotency guard ────────────────────────────────────────────────────
  try {
    const currentLabelIds = await getMessageLabelIds(gmail, email.messageId);
    const { data: labelList } = await gmail.users.labels.list({ userId: 'me' });
    const handledId = labelList.labels?.find((l) => l.name === LABEL_HANDLED)?.id;
    const needsHumanId = labelList.labels?.find((l) => l.name === LABEL_NEEDS_HUMAN)?.id;

    if (
      (handledId && currentLabelIds.includes(handledId)) ||
      (needsHumanId && currentLabelIds.includes(needsHumanId))
    ) {
      jsonLine({ messageId: email.messageId, decision: 'skip', reason: 'already_labeled' });
      return;
    }
  } catch (e) {
    // Non-fatal: log warning but continue rather than silently block everything
    process.stderr.write(`Warning: could not check existing labels — ${e.message}\n`);
  }

  // ── Step 5: act ──────────────────────────────────────────────────────────
  if (confidence === 'high') {
    // Auto-reply via n8n webhook
    try {
      const firstName = extractFirstName(email.from);
      const replyBody = await paraphraseFaqAnswer(faq, firstName);

      await sendReplyViaN8n({
        messageId: email.messageId,
        threadId: email.threadId,
        from: email.from,
        subject: email.subject,
        replyBody,
      });

      await addLabels(gmail, email.messageId, [LABEL_HANDLED]);

      jsonLine({
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'reply',
        confidence: 'high',
        faqId: faq.id,
        faqQuestion: faq.question,
        reasoning,
      });
    } catch (e) {
      await postSlackError(slack, `Auto-reply failed: ${e.message}`);
      jsonLine({ error: 'reply_error', message: e.message });
      process.exit(1);
    }
  } else {
    // Escalate to Slack
    try {
      await escalateToSlack(slack, { email, confidence, faq, reasoning });
      await addLabels(gmail, email.messageId, [LABEL_NEEDS_HUMAN, LABEL_HANDLED]);

      jsonLine({
        messageId: email.messageId,
        triage: 'inquiry',
        decision: 'escalate',
        confidence,
        faqId: faq?.id ?? null,
        faqQuestion: faq?.question ?? null,
        reasoning,
      });
    } catch (e) {
      await postSlackError(slack, `Escalation failed: ${e.message}`);
      jsonLine({ error: 'escalation_error', message: e.message });
      process.exit(1);
    }
  }
}

main().catch((e) => {
  process.stderr.write(`Fatal unhandled error: ${e.stack ?? e.message}\n`);
  process.exit(1);
});
