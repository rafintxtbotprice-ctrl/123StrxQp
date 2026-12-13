#!/usr/bin/env python3
"""Upload one rendered Short to the intended YouTube channel."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
EXPECTED_CHANNEL = "UCzgW6c4V7Sq_1RSJ1jMjR3g"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",default="output/short.mp4")
    parser.add_argument("--metadata",default="output/youtube_metadata.json")
    args=parser.parse_args()
    raw=os.environ.get("YOUTUBE_OAUTH_JSON","").strip()
    if not raw: raise SystemExit("Missing YOUTUBE_OAUTH_JSON secret; no upload attempted.")
    try: info=json.loads(raw)
    except json.JSONDecodeError as exc: raise SystemExit("YOUTUBE_OAUTH_JSON is invalid JSON.") from exc
    creds=Credentials.from_authorized_user_info(info,scopes=SCOPES)
    if not creds.valid:
        if not creds.refresh_token: raise SystemExit("OAuth JSON has no refresh_token; authorize again.")
        creds.refresh(Request())
    video=Path(args.video)
    meta=json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    if not video.exists() or video.stat().st_size<200_000: raise SystemExit("Rendered MP4 missing or too small.")
    yt=build("youtube","v3",credentials=creds,cache_discovery=False)
    channel_data=yt.channels().list(part="id",mine=True).execute()
    ids=[x.get("id") for x in channel_data.get("items",[])]
    if EXPECTED_CHANNEL not in ids:
        raise SystemExit(f"Authorized account does not own expected channel {EXPECTED_CHANNEL}; found {ids}. Upload blocked.")
    body={"snippet":{"title":meta["title"][:100],"description":meta["description"],
          "tags":meta.get("tags",[])[:500],"categoryId":meta.get("categoryId","24"),
          "defaultLanguage":"en","defaultAudioLanguage":"en"},
          "status":{"privacyStatus":"public","selfDeclaredMadeForKids":False,
          "license":"youtube","embeddable":True,"publicStatsViewable":True}}
    req=yt.videos().insert(part="snippet,status",body=body,
        media_body=MediaFileUpload(str(video),mimetype="video/mp4",chunksize=8*1024*1024,resumable=True))
    result=None
    while result is None:
        status,result=req.next_chunk()
        if status: print(f"Upload progress: {int(status.progress()*100)}%",flush=True)
    if not result.get("id"): raise SystemExit("YouTube returned no video ID.")
    print(json.dumps({"video_id":result["id"],"url":f"https://www.youtube.com/shorts/{result['id']}","privacy":"public"},indent=2))

if __name__=="__main__": main()
