# ✈️ InboxPilot

[![CI](https://github.com/jeffreyjeffwear-hash/inbox-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/jeffreyjeffwear-hash/inbox-pilot/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**An AI email agent for Gmail that runs free on GitHub Actions, learns from you, and never acts without your approval.**

Every 30 minutes InboxPilot reads your new Gmail, sorts it into labels, scores it for spam and phishing, and proposes what to do: draft a reply, unsubscribe, or move junk to Trash. Each proposal becomes an issue in a **private** GitHub repo. You comment `approve` or `reject` from your phone, and the next run carries it out. It also learns from what you approve, reject and fix in Gmail, so it gets more accurate the longer you use it.

```text
① Triage: categorize, score spam, propose actions
│ #  │ From                           │ Subject                                  │ Category      │ Spam │ Action                  │
│ 1  │ service@secure-paypa1-support… │ Your account has been limited - action … │ Spam          │  90  │ delete                  │
│ 2  │ hello@devweekly.test           │ Dev Weekly #212: Python 3.14 tips, Next… │ Newsletters   │   2  │ unsubscribe (one_click) │
│ 3  │ dana.brooks@knoxsoftware.test  │ Junior Software Engineer interview - Kn… │ Work/Jobs     │   2  │ reply                   │
│ 4  │ billing@cloudhost.test         │ Your receipt for invoice #4821           │ Receipts      │   2  │ -                       │
```
*(the output of `python -m inbox_pilot --demo`: a fake inbox, offline, no accounts needed)*

---

## Why I built it / what it shows

I built this as a portfolio project. It's a small but complete production system, not a notebook:

- **AI with guardrails.** The LLM's output is strict JSON that gets validated, and the model only ever *suggests*. A human approves every action that has side effects.
- **Classic ML next to the LLM.** A private scikit-learn model trains on my own corrections and is blended with the LLM and header heuristics. Its weight grows as it earns it.
- **Security and privacy by design.** The repo is public, but it holds no secrets, no email content in the logs, and no training data. Least-privilege tokens, encrypted learning data, and SSRF-safe unsubscribe calls.
- **Real integrations.** Gmail API (OAuth), the GitHub REST API (Issues and Contents), RFC 8058 one-click unsubscribe, SPF/DKIM/DMARC parsing.
- **Engineering hygiene.** Typed, small modules, 90 offline tests, ruff, CI, and a demo mode that runs in 3 seconds with no credentials.

## Features

| | |
|---|---|
| 📥 **Read** | Fetches new unread inbox mail with the Gmail API (OAuth refresh token, `gmail.modify` scope). |
| 🏷️ **Categorize** | Personal, Work/Jobs, School, Receipts, Newsletters, Promotions, Notifications, Spam, applied as `InboxPilot/<Category>` labels. Configurable. |
| 🛡️ **Spam check** | Header signals (SPF/DKIM/DMARC from `Authentication-Results`, Reply-To mismatch, brand-spoofing display names, mismatched/IP/punycode/shortened links, high-abuse TLDs) + LLM judgment + your local model, combined into a score with reasons. |
| ✍️ **Reply** | The LLM drafts a reply in *your* style, learned from replies you've edited. |
| 📭 **Unsubscribe** | RFC 8058 one-click HTTPS POST if the sender supports it; otherwise a `mailto:` unsubscribe sent through Gmail; otherwise it shows you the link to click yourself. |
| 🗑️ **Delete** | Moves mail to **Trash** only (recoverable for 30 days). It never permanently deletes. |
| ✅ **Approval queue** | One issue per proposed action in a private repo. Only comments from your login count. |
| 🧠 **Learns** | From your approvals, rejections, edited replies, label moves, Spam/Not spam marks and Trash restores. See [How it learns](#-how-it-learns). |
| 💸 **Free** | GitHub Actions (free for public repos) + the Gemini API free tier. |

## Architecture

```mermaid
flowchart LR
    subgraph GHA["GitHub Actions (public repo, cron every 30 min)"]
        P[pipeline.py]
        S[spam.py<br/>header + link signals]
        C[classify.py<br/>prompt + strict JSON]
        L[learn.py + ml.py<br/>feedback, local model, rules]
        U[unsubscribe.py<br/>RFC 8058 / mailto]
    end
    G[(Gmail API)]
    LLM[(Gemini free tier<br/>or any OpenAI-compatible API)]
    subgraph PRIV["Private repo: inbox-pilot-approvals"]
        I[Issues = approval queue]
        D[(inbox-pilot-data/<br/>examples, state, model<br/>encrypted)]
    end
    You((You, on your phone))

    G -- new unread mail --> P
    P --> S --> C
    C <--> LLM
    P <--> L
    L <--> D
    P -- one issue per proposal --> I
    You -- approve / reject / edit --> I
    I -- approved items, next run --> P
    P -- labels, reply, unsubscribe, trash --> G
    P --> U
    You -- moves labels, marks spam,<br/>restores from Trash --> G
```

**One run, step by step:**
1. Load the learning state from the private repo. Check recently processed mail for corrections you made in Gmail.
2. Carry out approved issues. Comment the result, close the issue, and record your decision as feedback.
3. Retrain the local model if new examples came in. Propose sender rules you've earned.
4. Triage new mail: header signals → LLM (with your few-shot examples) → local model → blended decision → labels and approval issues.
5. Save the learning state. Log **counts only**.

| Module | Responsibility |
|---|---|
| `gmail_client.py` | Gmail API wrapper behind a small `MailClient` protocol |
| `llm.py` | OpenAI-compatible providers, backoff on 429/5xx with `Retry-After`, JSON extraction, fallback chain |
| `classify.py` | Prompts and strict schema validation of the LLM's answer |
| `spam.py` | Deterministic header/link signals |
| `unsubscribe.py` | `List-Unsubscribe` parsing, safe one-click POST |
| `approvals.py` | GitHub Issues queue, comment parsing, issue rendering |
| `learn.py` / `ml.py` / `store.py` | Feedback capture, blending, rules, few-shot context / scikit-learn models / private encrypted storage |
| `pipeline.py` | Orchestrates one run |
| `demo.py`, `feedback_sim.py`, `stats.py` | `--demo`, simulated learning curve, `--stats` |

## 🔐 Privacy & security design

The **code repo is public**, and GitHub Actions logs in a public repo are public too. So:

- **No email content in logs.** Logs show only counts, accuracy, and opaque ids (a short SHA-256 of the message id). Exceptions are logged by *type*, since their messages can echo data. Third-party loggers are muted. A test (`test_logs_never_contain_email_content`) runs the whole pipeline and checks that no subject, address or body text appears in the logs.
- **No secrets in code.** Everything comes from GitHub Actions secrets or environment variables. `.gitignore` blocks `.env`, client secrets, tokens and learning data.
- **No data in the public repo.** Processed-message state is a Gmail label (`InboxPilot/Processed`), not a committed file. Training examples, learning state and the model live in the **private** approvals repo, written through the Contents API.
- **Encrypted learning data (optional, recommended).** Set `LEARNING_KEY` (a Fernet key) and every stored blob is encrypted and authenticated. Without the key, InboxPilot **never unpickles** the stored model. It retrains from the JSON examples instead, so a tampered `model.joblib` can't run code.
- **Human approval for every side effect.** Replies, unsubscribes and trashes run only after an `approve` comment from `APPROVER_LOGIN`. Comments from anyone else are ignored. After a failure, you have to approve again. Sender auto-rules need one explicit approval of the rule itself, and restoring a rule-trashed email suspends the rule.
- **The issue text can't redirect actions.** At execution time, the unsubscribe target and the reply recipient are re-read from Gmail, never from editable issue text.
- **Safe unsubscribe.** One-click POST only to `https://` hosts that aren't IPs, localhost, `.local`/`.internal`, or URLs with embedded credentials. Redirects are not followed. It never unsubscribes from spam, since that just confirms your address.
- **Prompt injection.** Email content is fenced and labelled as untrusted in the prompt. The LLM's output is schema-validated, and it can only *propose*. You approve.
- **Least privilege.** The workflow `GITHUB_TOKEN` is `contents: read`. The PAT is fine-grained and limited to one private repo (Issues + Contents). Gmail uses `gmail.modify`, which allows reading, labelling, sending and trashing but **not** permanent deletion.
- **Your LLM provider sees email text** (truncated to `max_body_chars`). Pick a provider whose data terms you accept: for example, Google's terms for *unpaid* Gemini API use may allow your content to be used to improve their products.

## 🚀 Quickstart: demo (no accounts, offline)

```bash
git clone https://github.com/jeffreyjeffwear-hash/inbox-pilot.git
cd inbox-pilot
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m inbox_pilot --demo          # add --fake-llm to force the offline LLM even if a key is set
python -m inbox_pilot --stats         # what the model knows (bootstrap data only, at first)
pip install -r requirements-dev.txt && pytest && ruff check .
```

The demo runs the real pipeline against in-memory fakes of Gmail, GitHub and HTTP. It covers triage, simulated approvals (including an edited reply), Gmail corrections, a learned sender rule auto-trashing new spam, and a learning curve where accuracy rises over rounds of corrections.

> **Android (Termux):** use `proot-distro install debian`, then `proot-distro login debian`, `apt install python3 python3-venv git`, and follow the steps above. scikit-learn installs from prebuilt wheels on Debian (glibc). Native Termux generally has no wheels for it.

## 🛠️ Full setup (about 30 minutes)

### 1. Create your copy of the code repo (public)
Fork or push this repo to `github.com/<you>/inbox-pilot`. Public repos get free GitHub Actions minutes.

### 2. Google Cloud project + Gmail API
1. Go to <https://console.cloud.google.com/> → **New project** (e.g. `inbox-pilot`).
2. **APIs & Services → Library** → enable **Gmail API**.
3. **Google Auth Platform / OAuth consent screen:**
   - User type **External**. Fill in the app name and your email.
   - **Audience:** publishing status **Testing**. Under **Test users**, add **your own Gmail address**.
   - **Data access:** add the scope `https://www.googleapis.com/auth/gmail.modify`.
4. **Clients → Create client → Desktop app.** Download the JSON (for example `client_secret.json`, which is git-ignored). Note the client ID and secret.

> Use a personal Gmail account. School or work Google Workspace accounts often block third-party apps unless an admin allows them.

### 3. Get a refresh token (run locally, once)
```bash
pip install google-auth-oauthlib
python scripts/get_refresh_token.py --client-secrets client_secret.json
# phone/tablet or headless: add --no-browser and open the printed URL in a browser on the SAME device
```
Approve the consent screen. You'll see a "Google hasn't verified this app" warning: choose **Advanced → Go to inbox-pilot**. This is expected, because it's your own app. The script prints the refresh token **once**. Put it straight into GitHub secrets (step 6), then run `clear`.

#### Keep the token from expiring
While the consent screen is in **Testing**, Google expires refresh tokens **after 7 days** (runs then fail with `invalid_grant`). Once everything works, go to **Audience → Publish app** (status **In production**). You don't need to submit it for verification for personal use, since unverified apps are capped at 100 users. Then re-run `get_refresh_token.py` and update the secret. Tokens can still be revoked if you change your Google password or remove the app's access.

### 4. Create the private approvals repo
Create **`<you>/inbox-pilot-approvals`** and set it to **Private**. Leave it empty, or add a README. InboxPilot creates its labels (`inbox-pilot`, `reply`, `delete`, …) and the `inbox-pilot-data/` folder by itself.
Tip: **Watch → All activity** on this repo, and turn on GitHub mobile notifications, so new proposals reach your phone.

### 5. Create a fine-grained personal access token
GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**
- **Repository access:** *Only select repositories* → `inbox-pilot-approvals`
- **Permissions → Repository:** **Issues: Read and write**, **Contents: Read and write** (for the learning data), Metadata: Read (set automatically)
- Pick an expiration and set yourself a reminder to rotate it.

### 6. Get an LLM key and add the secrets
Get a free Gemini API key at <https://aistudio.google.com/apikey>.
Then in the **code repo**: **Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `GMAIL_CLIENT_ID` / `GMAIL_CLIENT_SECRET` | from step 2 |
| `GMAIL_REFRESH_TOKEN` | from step 3 |
| `APPROVAL_REPO` | `<you>/inbox-pilot-approvals` |
| `APPROVAL_TOKEN` | the fine-grained PAT |
| `APPROVER_LOGIN` | your GitHub username (e.g. `jeffreyjeffwear-hash`) |
| `GEMINI_API_KEY` | your Gemini key |
| `LEARNING_KEY` *(recommended)* | output of `python scripts/generate_learning_key.py` |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` *(optional)* | any OpenAI-compatible fallback provider |

With the GitHub CLI: `gh secret set GEMINI_API_KEY` (it prompts for the value, so nothing lands in your shell history).

### 7. Enable Actions and do a dry run
In the **Actions** tab, enable workflows. Open **InboxPilot → Run workflow** with **dry_run** ticked. The log should show counts only. Then run it normally, or wait for the 30-minute schedule. New proposals appear as issues in the private repo.

Optional: pretrain the spam model on the public SpamAssassin corpus. It's downloaded at runtime and never committed:
```bash
APPROVAL_REPO=... APPROVAL_TOKEN=... LEARNING_KEY=... python scripts/pretrain_spamassassin.py --upload
```

## ✅ How to approve

Each issue shows the sender, subject, category, spam score with reasons, a summary, the draft reply (for replies), and a checklist. Comment one of these:

| Comment | Effect on the next run |
|---|---|
| `approve` | Does it, comments the result, closes the issue |
| `approve` + your own text on the following lines | Sends **your edited reply** instead of the draft (and learns your style) |
| `reject` | Does nothing, closes the issue, and learns from it (e.g. "this wasn't spam") |

Only comments by `APPROVER_LOGIN` count, and only the latest decision since the bot's last result comment. If an action fails, the issue stays open with a `failed` label. Comment `approve` again to retry.

**Rule issues** (`[rule] Auto-trash future mail from …`) work the same way. Approve once and the rule acts on its own from then on. Reject and it won't be proposed again.

## 🧠 How it learns

```mermaid
flowchart TB
    subgraph Feedback["Feedback captured every run"]
        A1[approve / reject on issues]
        A2[edited replies]
        G1[label moved between<br/>InboxPilot categories]
        G2[marked Spam / Not spam]
        G3[restored from Trash]
        G4[label left alone for 14 days<br/>= weak confirmation]
    end
    E[(examples.jsonl<br/>features only: sender domain,<br/>subject + 300-char snippet, header flags)]
    M[TF-IDF 1-2 grams → LogisticRegression<br/>spam model + category model]
    R[Sender rules<br/>e.g. 3 approved trashes → propose auto-trash]
    F[Few-shot context<br/>recent corrections + your reply style]
    B{Blend}
    Feedback --> E --> M --> B
    A1 --> R
    G1 --> R
    E --> F --> LLM[LLM prompt] --> B
    H[Header signals] --> B
    B --> Out[category + spam score + proposed action]
```

**Examples.** Every piece of feedback becomes a labelled example made of *features only*: sender domain, subject plus a 300-character snippet, and header flags. These are stored in the private repo (encrypted if `LEARNING_KEY` is set). Corrections replace earlier labels for the same message.

**Local model.** scikit-learn TF-IDF (unigrams and bigrams, plus synthetic `__dom_<domain>` and `__hdr_<flag>` tokens) → `LogisticRegression(class_weight="balanced")`. There's one model for spam and one for category. They retrain on every run that brings new examples, which takes milliseconds at this scale. The spam model works on day one, bootstrapped from 60 bundled synthetic examples, and can be pretrained on the SpamAssassin public corpus.

**Blend formula.** Let *H* = header score / 100, *L* = the LLM's spam probability, and *M* = the local model's spam probability.

```
n_eff  = personal_examples + 0.2 × min(bootstrap_and_pretrain_examples, 100)
q      = clamp((cv_accuracy − chance) / (1 − chance), 0, 1)   # 0.5 if unknown
w_m    = 0.6 × n_eff / (n_eff + 50) × q                         # local model weight

Spam score S = 100 × [ (1 − w_m) × (0.3·H + 0.7·L) + w_m × M ]
Guardrail:   if H ≥ 0.8 (several hard authentication failures) then S ≥ 90·H
Spam if S ≥ 60 (config: spam.threshold)
```

The local weight starts near 0.09 with bootstrap data only. It grows toward 0.6 as your examples accumulate, and it's scaled by cross-validated quality, so a model that's no better than chance gets **zero** weight. Categories blend the same way: the LLM's one-hot answer × (1 − w_c) + the model's probabilities × w_c, where w_c = 0.6 · n/(n+50) · q.

**Sender rules.** After `rule_threshold` (3) approved trashes from the same sender, with no restores, InboxPilot opens a rule issue. After 3 moves of one sender's mail into the same category, it proposes a label rule. Rules are inactive until you approve them. Restoring a rule-trashed message suspends the rule.

**Few-shot prompting.** Up to 5 of your recent corrections (same sender domain first) and 3 of your replies (edited ones first) are added to the LLM prompt, so drafts start sounding like you.

**Inspect it:** `python -m inbox_pilot --stats` shows examples learned by source, cross-validated accuracy, blend weights, rules, and the top spam signals. In CI it hides learned words and domains, because those logs are public. You can also run it from the Actions tab (**Run workflow → stats**).

From the demo's simulated feedback loop (a synthetic held-out set the bootstrap data has never seen):
```text
│ Round │ Jeff's corrections │ Local weight │ Spam acc │ Category acc │
│ 0     │ 0                  │ 0.09         │ 84%      │ n/a          │
│ 1     │ 12                 │ 0.16         │ 88%      │ 36%          │
│ 3     │ 36                 │ 0.22         │ 100%     │ 49%          │
│ 5     │ 60                 │ 0.31         │ 100%     │ 82%          │
```

## ⚙️ Configuration

`config.yaml` holds the categories, model and provider order, `max_emails_per_run`, `max_body_chars`, `dry_run`, the spam threshold, which action types get proposed, and all the learning knobs. Env overrides: `INBOX_PILOT_MODEL`, `INBOX_PILOT_DRY_RUN`.

```bash
python -m inbox_pilot                  # one real run (needs the env vars above)
python -m inbox_pilot --dry-run        # classify only
python -m inbox_pilot --stats          # learning stats
python -m inbox_pilot --data-dir ./learning-data   # local dev: store learning data in a folder (git-ignored)
```

## ⚠️ Limitations

- **GitHub Models is retired.** It was the original plan for a free LLM from Actions, but GitHub fully retired it on 2026-07-30. The default is the Gemini API free tier through its OpenAI-compatible endpoint, and any OpenAI-compatible API (OpenRouter, Groq, Azure AI Foundry, a local Ollama) can be added as a fallback.
- **Free-tier limits.** Free LLM tiers are rate-limited per minute and per day. InboxPilot throttles, backs off, and stops early on persistent `429`s. Unprocessed mail stays unread and unlabelled for the next run.
- **Scheduling.** GitHub may delay cron runs at busy times, and it **disables scheduled workflows in public repos after 60 days without repository activity**. Re-enable them in the Actions tab, or push a commit now and then.
- **OAuth Testing mode** expires the refresh token every 7 days (see the fix in step 3).
- **Feedback window.** Gmail corrections are noticed only for messages processed in the last 14 days (`learning.track_days`), and only up to 150 tracked messages per run, to stay within API quota.
- Mail is analysed as plain text (HTML is stripped). Attachments are ignored. At most one proposed action per email.
- The header heuristics are English-centric, and a brand-new sender rule needs a few examples first.
- An LLM can be wrong or manipulated by email content. That's exactly why nothing happens without your approval.

## License

[MIT](LICENSE) © 2026 Jeff Wear
