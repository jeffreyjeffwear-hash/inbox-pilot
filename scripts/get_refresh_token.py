#!/usr/bin/env python3
"""Get a Gmail OAuth refresh token for InboxPilot (run this LOCALLY, never in CI).

Usage:
    python scripts/get_refresh_token.py --client-secrets client_secret.json
    # or
    GMAIL_CLIENT_ID=... GMAIL_CLIENT_SECRET=... python scripts/get_refresh_token.py

On a phone/tablet (Termux / proot Debian) or a headless box, add --no-browser:
the script prints a URL; open it in a browser ON THE SAME DEVICE, approve, and
Google redirects to http://localhost:<port>, which this script is listening on.

The refresh token is printed exactly once. Put it straight into GitHub:
    Settings -> Secrets and variables -> Actions -> New repository secret
    name: GMAIL_REFRESH_TOKEN
Then clear your terminal scrollback. Never commit it or paste it into chats.
"""

from __future__ import annotations

import argparse
import os
import sys

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--client-secrets", help="OAuth client JSON downloaded from Google Cloud")
    ap.add_argument("--port", type=int, default=8765, help="local redirect port (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="print the URL instead of opening")
    args = ap.parse_args()

    from google_auth_oauthlib.flow import InstalledAppFlow

    if args.client_secrets:
        flow = InstalledAppFlow.from_client_secrets_file(args.client_secrets, SCOPES)
    else:
        cid, secret = os.environ.get("GMAIL_CLIENT_ID"), os.environ.get("GMAIL_CLIENT_SECRET")
        if not cid or not secret:
            print("Provide --client-secrets FILE or set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET.")
            return 2
        flow = InstalledAppFlow.from_client_config(
            {
                "installed": {
                    "client_id": cid,
                    "client_secret": secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": ["http://localhost"],
                }
            },
            SCOPES,
        )

    creds = flow.run_local_server(
        port=args.port,
        open_browser=not args.no_browser,
        access_type="offline",
        prompt="consent",  # forces Google to issue a refresh token every time
        authorization_prompt_message="Open this URL in a browser on this device:\n{url}\n",
        success_message="InboxPilot: authorised. You can close this tab.",
    )
    if not creds.refresh_token:
        print(
            "Google did not return a refresh token. Remove the app's access at "
            "https://myaccount.google.com/permissions and run this again."
        )
        return 1

    print("\n" + "=" * 72)
    print("GMAIL_REFRESH_TOKEN (shown once - copy it now):\n")
    print(creds.refresh_token)
    print("\nNext steps:")
    print("  1. GitHub repo -> Settings -> Secrets and variables -> Actions")
    print("  2. New repository secret: name GMAIL_REFRESH_TOKEN, paste the value")
    print("     (or: gh secret set GMAIL_REFRESH_TOKEN   and paste when prompted)")
    print("  3. Also add GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET as secrets")
    print("  4. Clear this terminal (e.g. `clear`), and never commit the token")
    print("Note: while the OAuth consent screen is in 'Testing', Google expires this token")
    print("after 7 days. See README -> 'Keep the token from expiring'.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
