import io,threading
import soundfile as sf
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from pydantic import BaseModel
import engine
app=FastAPI()
lock=threading.Lock()
class Request(BaseModel):
    text:str

@app.get('/')
def home(): return FileResponse('index.html')
@app.get('/health')
def health(): return {'adapter':engine.adapter.name,'device':'cpu'}
@app.post('/tts')
def generate(req:Request):
    text=engine.normalize_text(req.text)
    if not 1<=len(text)<=240 or '<|' in text:
        raise HTTPException(422,'Enter 1–240 characters without special tokens.')
    with lock:
        wav,info=engine.speak(text,engine.reference)
        if wav is None or not len(wav): raise HTTPException(502,'No speech generated. Try a shorter phrase.')
        out=io.BytesIO()
        sf.write(out,wav,engine.sr,format='WAV')
        return Response(out.getvalue(),media_type='audio/wav',headers={'X-Natural-Stop':str(info['ended'])})
