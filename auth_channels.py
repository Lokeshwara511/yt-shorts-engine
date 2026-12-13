import os
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
os.makedirs("tokens", exist_ok=True)

def authorize(channel_label: str, out_file: str):
    print(f"\n>>> Browser opening — select [{channel_label}] and click Allow...")
    flow = InstalledAppFlow.from_client_secrets_file("client_secret.json", SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    print(f"Saved: {out_file}")

if __name__ == "__main__":
    authorize("Bharat Unfolded", "tokens/token_bharat.json")
    authorize("Engineered Truth", "tokens/token_engineered.json")
    print("\nAll done! Both channel tokens are ready for GitHub Secrets.")
