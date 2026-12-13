#!/usr/bin/env python3
"""Generate one original, vertical horror/mystery Short with local open-source tools."""
from __future__ import annotations
import json, math, os, random, re, subprocess, sys, wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
VOICE_DIR = ROOT / ".cache" / "voice"
VOICE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
MODEL_FILE = "qwen2.5-7b-instruct-q4_k_m.gguf"
VOICE_REPO = "rhasspy/piper-voices"
VOICE_MODEL_PATH = "en/en_US/sam/medium/en_US-sam-medium.onnx"
VOICE_CONFIG_PATH = VOICE_MODEL_PATH + ".json"

PREMISES = [
 "A night cleaner finds an extra floor on an office elevator.",
 "A teenager receives voice notes from their own phone, timestamped tomorrow.",
 "A hotel mirror shows a second version of the room a few seconds behind.",
 "A train announcement names a passenger who has not boarded yet.",
 "A security camera shows someone standing behind a guard in an empty corridor.",
 "A library book contains notes predicting the next reader's choices.",
 "A radio host receives a call from someone who can hear the host's next sentence.",
 "An apartment doorbell rings at the same minute every night, but the hallway is empty.",
 "A photographer finds the same stranger appearing in pictures taken years apart.",
 "A game tester discovers a room that remembers a deleted save file.",
 "A courier receives a package in their own handwriting, delivered yesterday.",
 "A student finds tomorrow's date on a classroom attendance sheet.",
 "A closed cinema plays a film whose final scene shows its audience from behind.",
 "A sound engineer hears a second voice in recordings of an empty room.",
 "A night bus has one passenger whose reflection never appears in the windows.",
 "A caretaker discovers empty rooms appearing on a building's floor plan.",
]

SYSTEM = """Write original cinematic psychological horror and mystery for a broad English-speaking audience.
Use natural, specific spoken English, not generic AI prose. No gore, explicit violence, self-harm,
sexual content, real-world accusations, crime instructions, or claims that fiction is real.
Build tension with concrete clues and escalation; end with a clever, satisfying twist that reinterprets
an earlier detail. No dream twist, no unresolved cliffhanger. Return valid JSON only."""

FALLBACK_STORIES = [
    {
        "title": "The Elevator's Fourteenth Floor",
        "story": "At 2:13 a.m., Mara heard her office elevator stop on a floor the building did not have. The doors opened onto a narrow corridor, warm with dust and the smell of rain. At the far end stood a desk lamp, exactly like the one missing from her apartment. She stepped out. Her phone rang. The caller ID showed her own number, and a tired voice whispered, “Don't take the lamp.” Behind her, the elevator doors began to close. Mara grabbed the lamp anyway. Its shade flickered, revealing a small label underneath: PROPERTY OF FLOOR 14. The elevator had no button for fourteen. When she reached home, the lamp was already glowing beside her front door. A note beneath it read: “You left it here last night.”"
    },
    {
        "title": "The Tape From Tomorrow",
        "story": "Jonah was paid to archive recordings from a radio station that had been silent for twenty years. One tape contained tomorrow's weather report, read in his own voice. He laughed until the forecast mentioned the exact storm outside his window. Then the recording continued: “At 11:08, Jonah will hear three knocks.” The clock showed 11:07. He unplugged the studio door buzzer and waited. Three knocks sounded from inside the locked recording booth. Jonah opened it and found a fresh tape spinning on the deck. Its label said TODAY. He pressed play. His own voice calmly described a man entering the booth, finding the tape, and pressing play. The last line was different: “This time, he remembers to leave the microphone on.”"
    },
    {
        "title": "Room 316",
        "story": "Every night, the hotel's old clock stopped at 3:16. Nia mentioned it to the manager, who said the clock had been broken since the hotel opened. That evening, she photographed it to prove the hands never moved. In the picture, the clock showed 3:17—and the hallway behind her was full of guests. The corridor was empty when she turned around. She zoomed in. Every guest had their face turned toward her room, number 316. Nia called reception. The manager went quiet, then asked what room she was in. “Three sixteen,” she said. He whispered, “That's impossible. We sealed that room after the last guest checked out.” A knock came from inside her wardrobe. The clock outside ticked once. It was 3:16 again."
    },
    {
        "title": "The Passenger Who Wasn't There",
        "story": "The night train's announcement named a passenger who had not boarded: “Elias Vale, please return to carriage six.” Sam checked the empty carriage list. No Elias Vale. At the next station, a folded ticket slid beneath his seat. It was dated twenty years earlier, with Sam's full name printed on it. He asked the conductor, who stared at the ticket and quietly locked the doors. “You were supposed to get off here,” she said. Sam looked through the window. On the platform stood a younger version of himself, holding the same ticket. The train began moving. The announcement returned, but this time it said, “Elias Vale has been found.” Sam turned the ticket over. On the back, someone had written: “Don't let him board.”"
    },
    {
        "title": "Camera One",
        "story": "The museum's security monitor showed a visitor standing behind the night guard, although the gallery was empty. Luis checked every camera. The same visitor appeared in each room, always facing the lens. He called his supervisor, but the phone only played a recorded message: “Please remain where you are.” The visitor on screen raised one hand. Luis raised his own by mistake. The figure lowered its hand, then pointed toward the monitor's reflection. Luis finally noticed the glass behind him: the visitor was standing in the real room, not on the screen. He spun around. Nothing. On the monitor, the figure was gone. A new alert appeared: CAMERA 1 — OPERATOR MISSING. Luis looked at the empty chair in the reflection. Someone was sitting in it now."
    },
    {
        "title": "The Library's Last Page",
        "story": "A library book returned itself every morning, even though nobody borrowed it. Its pages were blank except for one sentence that changed daily. On Tuesday, it read: “Mina will choose the window seat.” Mina, the librarian, ignored it and sat at the desk. The next line appeared: “She always checks the door at noon.” At noon, the front door opened, but nobody entered. The book's final page slowly filled with a description of the library from above, including Mina's exact position. She shut it and placed it in the locked archive. The next morning, the book was back on her desk. This time the sentence read: “Mina finally looked up.” Above her, the ceiling tile was moving."
    }
]

def generate_story() -> dict:
    run_id = os.environ.get("GITHUB_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
    seed = int(re.sub(r"\D", "", run_id)[-8:] or "0")
    premise = PREMISES[seed % len(PREMISES)]
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    llm = Llama(model_path=model_path, n_ctx=4096, n_threads=4, verbose=False)
    base_prompt = f"""Create one original psychological-horror/mystery story for a 45-60 second YouTube Short.
INSPIRATION ONLY (do not simply summarize it): {premise}

Write 115-135 words in 8-11 complete sentences.
Write an actual scene, NOT a synopsis, outline, trailer description, or explanation.
Use one named protagonist, a specific place, and one ordinary object that becomes important.
Open with an immediate hook. Show a clear goal, a strange clue, a believable attempt to explain it,
then a second clue that makes the first clue mean something different. Finish with one precise,
logical reveal that answers the central mystery and pays off the earlier object/clue.
Include at least one short line of natural dialogue in quotation marks.
Use concrete actions, sensory details, and natural spoken English. Keep the cause-and-effect clear.
The final sentence must land as a satisfying reveal, not a question or a vague threat.
Avoid generic monsters, dream twists, fake news framing, gore, explicit violence, self-harm,
sexual content, crime instructions, and any claim that the fiction is a real event.
NEVER use phrases like "the twist is", "they eventually realize", "something feels off",
"powerful presence", "unsettling shadows emerge", or vague summary language.
Return valid JSON with exactly these keys: title, story, description, tags.
Title: 3-7 memorable words. Story: 115-135 words of finished prose.
Description: one sentence. Tags: array of 5-8 short strings."""
    errors = []
    for attempt in range(2):
        prompt = base_prompt if attempt == 0 else (
            base_prompt + "\nREVISION REQUIRED: The previous output failed the story-quality check. "
            "Rewrite the entire story as a coherent scene with quoted dialogue, 8-11 sentences, "
            "a clear physical clue, a believable false explanation, and a specific reveal. "
            "Do not pad the story with vague atmosphere."
        )
        response = llm.create_chat_completion(
            messages=[
                {"role":"system","content":SYSTEM + "\nYou are a disciplined short-fiction writer. Prioritize plot logic and originality over dramatic-sounding wording."},
                {"role":"user","content":prompt}
            ],
            response_format={"type":"json_object"},
            temperature=0.82 if attempt == 0 else 0.92,
            top_p=0.92,
            max_tokens=900,
            repeat_penalty=1.14
        )
        try:
            data = json.loads(response["choices"][0]["message"]["content"])
            title = str(data.get("title","")).strip()
            story = re.sub(r"\s+", " ", str(data.get("story",""))).strip()
            words = re.findall(r"[\w’'-]+", story)
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", story) if s.strip()]
            dialogue = re.findall(r"“[^”]{3,}”|\"[^\"]{3,}\"", story)
            banned = [
                "the twist is", "they eventually realize", "eventually, they realize",
                "something feels off", "something off about", "powerful presence",
                "unsettling shadows emerge", "their captor", "the person observing themselves",
                "more ominous shadows", "strange noises echo"
            ]
            bad_style = any(phrase in story.lower() for phrase in banned)
            valid = (
                title and len(title) <= 70 and 110 <= len(words) <= 145
                and 8 <= len(sentences) <= 13 and len(dialogue) >= 1
                and len(set(w.lower() for w in words)) >= 60 and not bad_style
            )
            if valid:
                data.update(title=title, story=story, seed=premise, created_utc=datetime.now(timezone.utc).isoformat())
                data["description"] = str(data.get("description","A fictional psychological horror mystery.")).strip()
                data["tags"] = [str(x).strip()[:30] for x in data.get("tags",[]) if str(x).strip()][:8]
                print(f"Story model passed quality gate on attempt {attempt+1} ({len(words)} words, {len(sentences)} sentences, dialogue present).", flush=True)
                return data
            errors.append(f"attempt {attempt+1}: {len(words)} words, {len(sentences)} sentences, {len(dialogue)} dialogue lines, banned_style={bad_style}")
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"attempt {attempt+1}: invalid JSON ({type(exc).__name__})")
    fallback = FALLBACK_STORIES[seed % len(FALLBACK_STORIES)].copy()
    fallback.update(
        description="A fictional psychological horror mystery with an unexpected final reveal.",
        tags=["horror stories","mystery stories","psychological horror","short fiction","shorts"],
        seed="Original fallback story; selected because the local model failed its length/format/quality check.",
        created_utc=datetime.now(timezone.utc).isoformat()
    )
    words = re.findall(r"[\w’'-]+", fallback["story"])
    if not 105 <= len(words) <= 150:
        raise RuntimeError(f"Fallback story failed quality gate ({len(words)} words).")
    print(f"Model output failed twice ({'; '.join(errors)}); using original fallback story.", flush=True)
    return fallback

def voice_files() -> Path:
    model = VOICE_DIR / "en_US-sam-medium.onnx"
    config = Path(str(model) + ".json")
    for p, rel in ((model,VOICE_MODEL_PATH),(config,VOICE_CONFIG_PATH)):
        if not p.exists():
            p.write_bytes(__import__("urllib.request").request.urlopen(
                f"https://huggingface.co/{VOICE_REPO}/resolve/main/{rel}", timeout=90).read())
    if model.stat().st_size < 10_000_000:
        raise RuntimeError("Piper voice download looks incomplete.")
    return model

def synthesize(text: str, dest: Path) -> None:
    model = voice_files()
    subprocess.run([sys.executable,"-m","piper_tts","-m",str(model),"-f",str(dest),"--",text],
                   check=True, timeout=300)
    if not dest.exists() or dest.stat().st_size < 10_000:
        raise RuntimeError("Narration synthesis produced no usable WAV.")

def duration(path: Path) -> float:
    with wave.open(str(path),"rb") as f:
        return f.getnframes()/f.getframerate()

def ambient(path: Path, seconds: float, sr: int=22050) -> None:
    t=np.arange(max(1,int(sr*seconds)),dtype=np.float32)/sr
    slow=0.5+0.5*np.sin(2*np.pi*0.05*t)
    a=0.045*np.sin(2*np.pi*(48+4*slow)*t)+0.018*np.sin(2*np.pi*73*t)
    a+=0.008*np.sin(2*np.pi*112*t+0.5*np.sin(2*np.pi*0.08*t))
    rng=np.random.default_rng(8721)
    a+=rng.normal(0,0.0012,len(t)).astype(np.float32)
    fade=np.minimum(1,t/1.1)*np.minimum(1,np.maximum(0,seconds-t)/1.5)
    pcm=(np.clip(a*fade,-0.2,0.2)*32767).astype("<i2")
    with wave.open(str(path),"wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr); f.writeframes(pcm.tobytes())

def font(size:int,bold:bool=True):
    p="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p,size) if Path(p).exists() else ImageFont.load_default()

def wrap(text:str,limit:int):
    lines=[]; line=""
    for word in text.split():
        candidate=(line+" "+word).strip()
        if len(candidate)>limit and line: lines.append(line); line=word
        else: line=candidate
    if line: lines.append(line)
    return lines

def render(story:str,title:str,voice:Path,video:Path,thumbnail:Path) -> None:
    w,h,fps=720,1280,24
    seconds=duration(voice); frames=math.ceil(seconds*fps)
    title_font,cap_font,small=font(42),font(40),font(18,False)
    tokens=story.split(); groups=[" ".join(tokens[i:i+5]) for i in range(0,len(tokens),5)]
    spans=[]; cursor=0
    for g in groups:
        n=len(g.split()); start=seconds*cursor/max(1,len(tokens)); cursor+=n
        spans.append((start,seconds*cursor/max(1,len(tokens)),g))
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s",f"{w}x{h}","-r",str(fps),"-i","-","-i",str(voice),"-i",str(OUT/"ambient.wav"),
         "-filter_complex","[2:a]volume=0.16[bg];[1:a][bg]amix=inputs=2:duration=first:dropout_transition=2[a]",
         "-map","0:v:0","-map","[a]","-c:v","libx264","-preset","veryfast","-crf","23",
         "-pix_fmt","yuv420p","-c:a","aac","-b:a","144k","-shortest",str(video)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    rng=random.Random(31415); particles=[(rng.randrange(w),rng.randrange(h),rng.uniform(.3,1.4)) for _ in range(65)]
    try:
        for i in range(frames):
            sec=i/fps
            y=np.linspace(0,1,h,dtype=np.float32)[:,None,None]
            top=np.array([4,5,12],dtype=np.float32)[None,None,:]
            bottom=np.array([14,8,28],dtype=np.float32)[None,None,:]
            arr=np.clip((top*(1-y)+bottom*y).repeat(w,axis=1),0,255).astype(np.uint8)
            im=Image.fromarray(arr,"RGB").convert("RGBA")
            glow=Image.new("RGBA",(w,h),(0,0,0,0)); gd=ImageDraw.Draw(glow)
            gd.ellipse((w*.23,h*.18,w*.77,h*.69),fill=(80,30,150,int(18+12*(.5+.5*math.sin(sec*.8)))))
            im=Image.alpha_composite(im,glow.filter(ImageFilter.GaussianBlur(95)))
            d=ImageDraw.Draw(im,"RGBA"); vx,vy=w/2,h*.49
            d.line((vx,vy,0,h*.92),fill=(105,68,180,95),width=3)
            d.line((vx,vy,w,h*.92),fill=(105,68,180,95),width=3)
            for k in range(18):
                p=(k/18+sec*.18)%1; yy=vy+p*p*h*.44; half=(yy-vy)*1.2
                d.line((vx-half,yy,vx+half,yy),fill=(112,70,190,int(18+p*68)),width=2)
            scale=.82+.04*math.sin(sec*.9); rw,rh=150*scale,290*scale
            d.rounded_rectangle((vx-rw/2,vy-rh*.66,vx+rw/2,vy+rh*.34),radius=22,outline=(132,75,205,140),width=4)
            for px,py,speed in particles:
                yy=(py-sec*speed*24)%h; xx=(px+math.sin(sec*.7+py)*10)%w
                d.ellipse((xx,yy,xx+3,yy+3),fill=(170,150,220,100))
            d.text((w/2,65),"ORIGINAL DARK FICTION",font=small,fill=(180,160,210,190),anchor="ma")
            for j,line in enumerate(wrap(title.upper(),22)[:2]):
                d.text((w/2,125+j*52),line,font=title_font,fill=(246,241,255,255),anchor="ma",stroke_width=2,stroke_fill=(15,10,24,230))
            caption=next((g for a,b,g in spans if a<=sec<b),groups[-1])
            for j,line in enumerate(wrap(caption,26)[:2]):
                d.text((w/2,int(h*.76)+j*56),line,font=cap_font,fill="white",anchor="mm",stroke_width=5,stroke_fill="black")
            d.rounded_rectangle((54,h-72,w-54,h-61),radius=6,fill=(80,75,105,90))
            d.rounded_rectangle((54,h-72,54+(w-108)*min(1,sec/max(seconds,.1)),h-61),radius=6,fill=(177,110,235,220))
            frame=im.convert("RGB")
            if i==0: frame.save(thumbnail,quality=92)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        code=proc.wait(timeout=900)
        if code: raise RuntimeError(f"FFmpeg failed with exit code {code}")
    except Exception:
        if proc.stdin and not proc.stdin.closed: proc.stdin.close()
        proc.kill(); proc.wait(); raise
    if not video.exists() or video.stat().st_size<200_000: raise RuntimeError("Output MP4 missing or invalid.")

def main():
    print("Generating original story…",flush=True)
    data=generate_story()
    (OUT/"story.txt").write_text(data["story"],encoding="utf-8")
    (OUT/"metadata.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    voice=OUT/"narration.wav"; synthesize(data["story"],voice)
    seconds=duration(voice); ambient(OUT/"ambient.wav",seconds)
    render(data["story"],data["title"],voice,OUT/"short.mp4",OUT/"thumbnail.jpg")
    meta={"title":data["title"],"description":data["description"]+"\n\nFictional story. Original procedural visuals and synthetic narration.\n\n#Shorts #Horror #Mystery",
          "tags":list(dict.fromkeys(data["tags"]+["horror stories","mystery stories","psychological horror","shorts"])),
          "categoryId":"24","defaultLanguage":"en","durationSeconds":round(seconds,2),
          "visuals":"original procedural animation; not third-party gameplay footage",
          "selfDeclaredMadeForKids":False}
    (OUT/"youtube_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"title":data["title"],"durationSeconds":round(seconds,2),"videoBytes":(OUT/"short.mp4").stat().st_size}),flush=True)

if __name__=="__main__": main()
