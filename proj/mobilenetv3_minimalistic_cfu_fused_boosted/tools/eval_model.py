import sys, glob, os, random, re
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf
from PIL import Image
imgs=sorted(set(sum([glob.glob(os.path.join(sys.argv[2],"**",e),recursive=True) for e in ("*.jpg","*.jpeg","*.JPEG","*.png")],[])))
wn=sorted({re.match(r"(n\d+)_",os.path.basename(f)).group(1) for f in imgs})
random.Random(0).shuffle(imgs)
held=imgs[500:]
it=tf.lite.Interpreter(model_path=sys.argv[1]); it.allocate_tensors()
i=it.get_input_details()[0]; o=it.get_output_details()[0]
t1=t5=0
for f in held:
    y=wn.index(re.match(r"(n\d+)_",os.path.basename(f)).group(1))
    x=np.asarray(Image.open(f).convert("RGB").resize((224,224),Image.BILINEAR),dtype=np.float32)[None]
    if i["dtype"]==np.int8: x=(x-128).astype(np.int8)
    it.set_tensor(i["index"],x); it.invoke(); p=it.get_tensor(o["index"])[0].astype(np.float32)
    top=np.argsort(-p)[:5]; t1+=int(top[0]==y); t5+=int(y in top)
print(os.path.basename(sys.argv[1]),"held-out %d photos: top-1 %.1f%% top-5 %.1f%%"%(len(held),100*t1/len(held),100*t5/len(held)), "in",i["dtype"].__name__,i["quantization"],"out",o["quantization"])
