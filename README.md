# 123StrxQp — automated Shorts starter

This is an experimental free-code pipeline for generating one original English psychological-horror/mystery Short per run.

## Output
- A vertical 9:16 MP4 with narration, timed captions and original procedural corridor animation.
- An opening-frame thumbnail image.
- Story and YouTube metadata JSON.

The animation is original computer-generated scenery, **not Roblox or Call of Duty gameplay**. Do not label it as captured gameplay. No third-party music or game footage is used.

## Publishing safety
Scheduled uploads are OFF by default. The scheduled job runs only when repository Actions variable AUTO_PUBLISH is exactly true. Manual dispatch defaults to building a preview only. A public upload happens only when a manual run explicitly sets publish=true, or when scheduled publishing is intentionally enabled.

The uploader checks that the authorized Google account owns channel UCzgW6c4V7Sq_1RSJ1jMjR3g. It uploads public and declares the video not made for kids; that declaration is appropriate only while the content remains general-audience rather than child-directed. Video location is omitted because the video is not recorded in the United States. Comments follow the channel's existing YouTube settings.

## One-time YouTube OAuth setup
1. Create a Google Cloud project and enable YouTube Data API v3.
2. Configure OAuth consent for the Google account that owns the target channel.
3. Create an OAuth client and authorize these scopes:
   - https://www.googleapis.com/auth/youtube.upload
   - https://www.googleapis.com/auth/youtube.readonly
4. Save the authorized-user JSON (including refresh token, client ID and client secret) as a GitHub Actions repository secret named YOUTUBE_OAUTH_JSON. Never commit it or send it in chat.

Google OAuth apps left in Testing can issue refresh tokens that expire after seven days. For unattended operation, configure the consent screen appropriately and review Google's current requirements. Never share the secret with anyone.

## Test sequence
1. Run Actions → Build and publish one Short → Run workflow, keep publish=false.
2. Download the artifact and check the actual story, voice, pacing, captions and visuals.
3. Only after a successful preview and OAuth check should you run a one-time public test.
4. Set repository variable AUTO_PUBLISH=true only after that public test is accepted. Set it to false to stop scheduled uploads.

## Costs and reliability
The source code uses open-source tools and standard GitHub-hosted runners are free for public repositories under GitHub's current policy. A local language-model download and CPU compilation can still take substantial time. This workflow has not yet been proven to complete reliably three times daily. Do not assume a guaranteed 2–3 finished videos each day until repeated runs succeed.

Qwen2.5-1.5B-Instruct-GGUF is Apache-2.0 licensed. The selected Piper en_US-sam voice model is listed as MIT by its model repository. Recheck model and voice licences before monetizing. The stories are synthetic fiction, not reports of real events.
