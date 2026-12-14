import json,re,unicodedata,os
from pathlib import Path
import torch,numpy as np,librosa
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from peft import PeftModel
from sparktts.models.audio_tokenizer import BiCodecTokenizer
from inputs import locate
adapter,reference=locate()
torch.set_num_threads(int(os.getenv("TORCH_THREADS","4")))
MAX_LEN=2048
BASE='/cache/Spark-TTS-0.5B'
snapshot_download('unsloth/Spark-TTS-0.5B', local_dir=BASE)
tokenizer=AutoTokenizer.from_pretrained(BASE+'/LLM')
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
base=AutoModelForCausalLM.from_pretrained(BASE+'/LLM',torch_dtype=torch.float32,attn_implementation='sdpa')

model=PeftModel.from_pretrained(base,str(adapter)).eval()
G=re.compile(r'<\|bicodec_global_(\d+)\|>'); S=re.compile(r'<\|bicodec_semantic_(\d+)\|>')
def marker(s):
    ids=tokenizer.encode(s,add_special_tokens=False)
    assert len(ids)==1 and tokenizer.convert_ids_to_tokens(ids[0])==s, s
    return ids[0]
START=marker('<|start_semantic_token|>'); END=marker('<|end_semantic_token|>'); EOS=marker('<|im_end|>')
assert EOS==tokenizer.eos_token_id and END!=EOS
SEM={i:int(S.fullmatch(t).group(1)) for t,i in tokenizer.get_vocab().items() if S.fullmatch(t)}
def normalize_text(x): return ' '.join(unicodedata.normalize('NFC',x).split())

def prompt_for(text,ref):
    g=''.join(f'<|bicodec_global_{i}|>' for i in G.findall(ref['text']))
    assert len(G.findall(ref['text']))==32
    return '<|task_tts|><|start_content|>'+normalize_text(text)+'<|end_content|><|start_global_token|>'+g+'<|end_global_token|><|start_semantic_token|>'

audio_tokenizer=BiCodecTokenizer(BASE,torch.device('cpu'))
audio_tokenizer.model.eval(); sr=audio_tokenizer.config['sample_rate']
def decode_audio(g,s):
    with torch.inference_mode():
        return np.asarray(audio_tokenizer.detokenize(torch.tensor(g,device='cpu',dtype=torch.long).unsqueeze(0),torch.tensor(s,device='cpu',dtype=torch.long).unsqueeze(0))).squeeze()
from transformers import LogitsProcessor, LogitsProcessorList
class SpeechOnly(LogitsProcessor):
    def __init__(self): self.allowed=None
    def __call__(self,input_ids,scores):
        if self.allowed is None: self.allowed=torch.tensor(sorted([*SEM,END,EOS]),device=scores.device)
        masked=torch.full_like(scores,-float('inf')); masked[:,self.allowed]=scores[:,self.allowed]
        return masked
@torch.inference_mode()
def speak(text,reference,constrained=True,seed=3407,max_tokens=900):
    text=normalize_text(text); assert text and '<|' not in text
    inp=tokenizer(prompt_for(text,reference),return_tensors='pt',add_special_tokens=False).to('cpu')
    n=inp.input_ids.shape[1]; assert n<MAX_LEN
    torch.manual_seed(seed)
    out=model.generate(**inp,max_new_tokens=min(max_tokens,MAX_LEN-n),do_sample=True,temperature=.8,top_k=50,top_p=.95,eos_token_id=[END,EOS],pad_token_id=tokenizer.pad_token_id,logits_processor=LogitsProcessorList([SpeechOnly()]) if constrained else LogitsProcessorList(),use_cache=True)
    new=out[0,n:].tolist(); invalid=[i for i in new if i not in SEM and i not in (END,EOS)]
    s=[SEM[i] for i in new if i in SEM]; ended=bool(new and new[-1] in (END,EOS))
    print('Text:',text,'| Semantic:',len(s),'| Invalid:',len(invalid),'| Natural stop:',ended)
    if not s: print('No audio generated'); return None,dict(ended=ended,invalid=len(invalid),tokens=0)
    wav=decode_audio(list(map(int,G.findall(reference['text']))),s)
    raw_duration=len(wav)/sr
    _, bounds=librosa.effects.trim(wav,top_db=35,frame_length=1024,hop_length=256)
    wav=wav[:min(len(wav),int(bounds[1]+.15*sr))]
    print('Raw duration:',round(raw_duration,2),'Trimmed:',round(len(wav)/sr,2))

    return wav,dict(ended=ended)

