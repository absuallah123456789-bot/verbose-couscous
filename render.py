#!/usr/bin/env python3
"""Lyric video: everything he touches turns to gold.  Needs: ffmpeg, numpy, Pillow."""
import argparse, json, math, os, subprocess, sys, functools, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BEAT, B0 = 60/176, 0.34
INK=(34,36,60); BLUE=(52,84,190); PAPER=(244,236,216); NIGHT=(17,14,32)
GOLD=(238,182,52); LGOLD=(255,224,128); DGOLD=(150,100,18); RED=(214,62,54); WHITE=(250,246,236)
TAU=math.tau

p = argparse.ArgumentParser()
p.add_argument("--song", default=os.path.join(HERE,"song.mp3")); p.add_argument("--words", default=os.path.join(HERE,"words.json"))
p.add_argument("--out", default="my_ordinary_life.mp4")
p.add_argument("--width", type=int, default=1920); p.add_argument("--height", type=int, default=1080)
p.add_argument("--fps", type=int, default=60); p.add_argument("--jobs", type=int, default=max(1,min(8,(os.cpu_count() or 2)-1)))
p.add_argument("--duration", type=float); p.add_argument("--stills", help="comma separated times: save PNGs only")
p.add_argument("--segment", type=int, help=argparse.SUPPRESS); p.add_argument("--crf", type=int, default=19)
A = p.parse_args()
W,H,FPS = A.width, A.height, A.fps
U = min(W/1920, H/1080)          # design unit
CW, CH = W/U, H/U                # canvas size in design units
CX = CW/2
def S(v): return int(round(v*U))

LINES = json.load(open(A.words, encoding="utf-8"))
def clamp(x,a=0,b=1): return max(a,min(b,x))
def ease(x): x=clamp(x); return x*x*(3-2*x)
def back(x): x=clamp(x); c=2.0; return 1+(c+1)*(x-1)**3+c*(x-1)**2
def lerp(a,b,t): return a+(b-a)*t
def mix(a,b,t): return tuple(int(lerp(x,y,clamp(t))) for x,y in zip(a,b))
def rnd(i,k=0): return (math.sin(i*127.1+k*311.7)*43758.5453)%1.0
def beatpulse(t): return math.exp(-((t-B0)%BEAT)*9)

# ---------- audio spectrum ----------
SR=22050; AUDIO=None; DUR=231.0
def load_audio():
    global AUDIO,DUR
    raw=subprocess.run(["ffmpeg","-v","error","-i",A.song,"-map","0:a","-f","f32le","-ac","1","-ar",str(SR),"-"],capture_output=True,check=True).stdout
    AUDIO=np.frombuffer(raw,np.float32); DUR=A.duration or len(AUDIO)/SR
NB=48
EDGES=np.unique(np.round(np.geomspace(4,800,NB+1)).astype(int))
@functools.lru_cache(maxsize=64)
def spec_at(n):
    c=int(n/60*SR); x=AUDIO[max(0,c-1024):c+1024]
    if len(x)<2048: x=np.pad(x,(0,2048-len(x)))
    m=np.abs(np.fft.rfft(x*np.hanning(2048)))
    v=np.array([m[a:b].mean() for a,b in zip(EDGES[:-1],EDGES[1:])])
    v=np.clip((np.log10(v+1e-3)+.3)/2.2,0,1)
    return np.interp(np.linspace(0,1,NB),np.linspace(0,1,len(v)),v)
def spectrum(t):   # short decay, independent of frame rate
    n=int(t*60); return np.maximum.reduce([spec_at(max(0,n-k*2))*(.78**k) for k in range(4)])

# ---------- fonts & word sprites ----------
FONTS={"big":"DelaGothicOne.ttf","hand":"PatrickHand.ttf","serif":"DMSerifItalic.ttf"}
@functools.lru_cache(maxsize=128)
def font(name,px): return ImageFont.truetype(os.path.join(HERE,"fonts",FONTS[name]),max(8,px))
def goldfill(w,h):
    y=np.linspace(0,1,h)[:,None,None]
    c=np.where(y<.5, np.array(LGOLD)+(np.array(GOLD)-LGOLD)*(y*2), np.array(GOLD)+(np.array((188,128,24))-GOLD)*(y*2-1))
    return Image.fromarray(np.repeat(c,w,1).astype(np.uint8),"RGB")
@functools.lru_cache(maxsize=1024)
def sprite(text,name,px,fill,stroke=None,shadow=None):
    f=font(name,px); sw=max(2,px//14) if stroke else 0; off=max(2,px//16) if shadow else 0
    l,t,r,b=f.getbbox(text,stroke_width=sw); asc,desc=f.getmetrics(); pad=sw+4
    w=r-l+2*pad+off; h=asc+desc+2*pad+off
    im=Image.new("RGBA",(w,h)); d=ImageDraw.Draw(im); o=(pad-l,pad)
    if shadow: d.text((o[0]+off,o[1]+off),text,font=f,fill=shadow,stroke_width=sw,stroke_fill=shadow)
    if stroke: d.text(o,text,font=f,fill=stroke,stroke_width=sw,stroke_fill=stroke)
    if fill=="gold":
        m=Image.new("L",(w,h)); ImageDraw.Draw(m).text(o,text,font=f,fill=255); im.paste(goldfill(w,h),(0,0),m)
    else: d.text(o,text,font=f,fill=fill)
    return im
def put(img,sp,x,y,scale=1,angle=0,alpha=1,sx=1):
    """centre sprite at design coords"""
    if alpha<=.01 or scale<=.02: return
    if abs(scale-1)>.005 or abs(sx-1)>.005:
        sp=sp.resize((max(1,int(sp.width*scale*sx)),max(1,int(sp.height*scale))),Image.BILINEAR)
    if abs(angle)>.3: sp=sp.rotate(angle,Image.BICUBIC,expand=True)
    m=sp.getchannel("A")
    if alpha<.99: m=m.point(lambda v:int(v*alpha))
    img.paste(sp,(S(x)-sp.width//2,S(y)-sp.height//2),m)
def text(img,s,x,y,size,fill,name="hand",alpha=1,scale=1,angle=0,stroke=None):
    put(img,sprite(s,name,S(size),fill,stroke),x,y,scale,angle,alpha)

# ---------- antialiased doodle layer ----------
class Pen:
    """draw in local design units on a 2x layer centred at (cx,cy)"""
    def __init__(s,w,h,cx,cy):
        s.k=2*U; s.w,s.h,s.cx,s.cy=w,h,cx,cy
        s.im=Image.new("RGBA",(S(w)*2,S(h)*2)); s.d=ImageDraw.Draw(s.im)
    def P(s,x,y): return ((x+s.w/2)*s.k,(y+s.h/2)*s.k)
    def line(s,pts,col=INK,wd=7):
        q=[s.P(*a) for a in pts]; r=wd*s.k/2
        s.d.line(q,fill=col,width=max(1,int(2*r)),joint="curve")
        for x,y in (q[0],q[-1]): s.d.ellipse((x-r,y-r,x+r,y+r),fill=col)
    def poly(s,pts,fill=None,out=None,wd=6):
        q=[s.P(*a) for a in pts]
        if fill: s.d.polygon(q,fill=fill)
        if out: s.line(list(pts)+[pts[0]],out,wd)
    def oval(s,x,y,rx,ry,fill=None,out=None,wd=6):
        a,b=s.P(x-rx,y-ry); c,d=s.P(x+rx,y+ry)
        s.d.ellipse((a,b,c,d),fill=fill,outline=out,width=max(1,int(wd*s.k)) if out else 0)
    def rect(s,x0,y0,x1,y1,fill=None,out=None,wd=6,r=8):
        a,b=s.P(x0,y0); c,d=s.P(x1,y1)
        s.d.rounded_rectangle((a,b,c,d),radius=r*s.k,fill=fill,outline=out,width=max(1,int(wd*s.k)) if out else 0)
    def arc(s,x,y,rx,ry,a0,a1,col=INK,wd=7):
        s.line([(x+rx*math.cos(math.radians(a)),y+ry*math.sin(math.radians(a))) for a in np.linspace(a0,a1,24)],col,wd)
    def paste(s,img,angle=0,alpha=1,scale=1):
        im=s.im.reduce(2)
        if scale!=1: im=im.resize((max(1,int(im.width*scale)),max(1,int(im.height*scale))),Image.BILINEAR)
        put(img,im,s.cx,s.cy,1,angle,alpha)

# ---------- the figure ----------
def figure(img,x,y,sc,gold,pose="stand",t=0,eyes="open",mouth="smile",night=False):
    """y = hips. gold 0..1 rises from the feet"""
    ink = WHITE if night else INK; body = NIGHT if night else PAPER
    pn=Pen(560*sc,640*sc,x,y-40*sc)
    bob=math.sin((t-B0)/BEAT*math.pi)*4
    def T(a): return (a[0]*sc,(a[1]+40)*sc)
    hip=(0,0); neck=(0,-120+bob); head=(0,-190+bob)
    arms={"stand":[[(-48,-60),(-62,5)],[(48,-60),(62,5)]],
          "up":[[(-75,-135),(-118,-205)],[(75,-135),(118,-205)]],
          "reach":[[(-48,-60),(-62,5)],[(80,-105),(165,-112)]],
          "fly":[[(-95,-105),(-175,-135)],[(95,-105),(175,-135)]],
          "sit":[[(-60,-55),(-35,-5)],[(60,-55),(35,-5)]],
          "cheek":[[(-48,-60),(-62,5)],[(75,-75),(40,-160)]]}[pose]
    legs=[[(-32,75),(-42,150)],[(32,75),(42,150)]]
    if pose=="sit": legs=[[(-95,22),(25,55)],[(95,22),(-25,55)]]
    if pose=="fly": legs=[[(-25,75),(-55,140)],[(30,70),(75,128)]]
    limbs=[[T((0,neck[1]+15)),T(e),T(h)] for e,h in arms]+[[T((0,0)),T(k),T(f)] for k,f in legs]
    torso=[T((0,neck[1])),T(hip)]
    def shapes(q,col,extra):
        for l in limbs: q.line(l,col,(22+extra)*sc)
        q.line(torso,col,(54+extra)*sc)
        q.oval(*T(head),(68+extra/2)*sc,(68+extra/2)*sc,fill=col)
    shapes(pn,ink,14); shapes(pn,body,0)
    if gold>0.005:
        m=Pen(pn.w,pn.h,x,y); shapes(m,(255,255,255,255),0)
        mask=m.im.getchannel("A"); top=(-260+bob) ; bot=165
        level=pn.P(0,((lerp(bot,top,gold))+40)*sc)[1]
        md=ImageDraw.Draw(mask)
        wave=[(i,level+math.sin(i/(26*U)+t*5)*7*U) for i in range(0,mask.width+20,int(max(4,20*U)))]
        md.polygon([(0,-5),(mask.width,-5)]+wave[::-1],fill=0)
        pn.im.paste(goldfill(*pn.im.size).convert("RGBA"),(0,0),mask)
    hx,hy=T(head); fc=INK if (not night or gold>.75) else WHITE
    for ex in (-25,25):
        if eyes=="closed": pn.arc(hx+ex*sc,hy-10*sc,13*sc,8*sc,10,170,fc,6*sc)
        elif eyes=="wide": pn.oval(hx+ex*sc,hy-9*sc,14*sc,18*sc,fill=WHITE,out=INK,wd=4*sc); pn.oval(hx+ex*sc,hy-9*sc,5*sc,6*sc,fill=INK)
        else: pn.oval(hx+ex*sc,hy-10*sc,7*sc,10*sc,fill=fc)
    if mouth=="smile": pn.arc(hx,hy+14*sc,28*sc,20*sc,15,165,fc,6*sc)
    elif mouth=="o": pn.oval(hx,hy+28*sc,11*sc,14*sc,fill=fc)
    elif mouth=="flat": pn.line([(hx-18*sc,hy+28*sc),(hx+18*sc,hy+28*sc)],fc,6*sc)
    pn.paste(img)

# ---------- backgrounds ----------
def make_paper():
    g=np.random.default_rng(3)
    a=np.full((H,W,3),PAPER,float)+g.normal(0,3,(H,W,1))
    yy,xx=np.mgrid[0:H,0:W]; v=((xx/W-.5)**2+(yy/H-.5)**2)
    a-=v[...,None]*45
    im=Image.fromarray(np.clip(a,0,255).astype(np.uint8)); d=ImageDraw.Draw(im)
    for y in range(S(120),H,S(62)): d.line([(0,y),(W,y)],fill=(188,200,222),width=max(1,S(2)))
    d.line([(S(130),0),(S(130),H)],fill=(226,150,140),width=max(1,S(3)))
    for y in (CH*.2,CH*.5,CH*.8): d.ellipse((S(45),S(y)-S(22),S(89),S(y)+S(22)),fill=(70,62,60))
    return im
def make_night(warm=0):
    yy,xx=np.mgrid[0:H,0:W]
    r=np.sqrt((xx/W-.5)**2+((yy/H-.45)*.8)**2)[...,None]
    c0=np.array((52,36,68) if not warm else (84,54,30)); c1=np.array((9,8,20))
    a=c0+(c1-c0)*np.clip(r*1.8,0,1)+np.random.default_rng(5).normal(0,1.6,(H,W,1))
    return Image.fromarray(np.clip(a,0,255).astype(np.uint8))
BG={}
def bg(name):
    if name not in BG: BG[name]=make_paper() if name=="paper" else make_night(name=="warm")
    return BG[name].copy()

# ---------- timeline ----------
def section(t):
    for a,name in ((0,"jp"),(8.2,"intro"),(30,"v1"),(63.1,"pre"),(73.7,"c1"),(96.8,"brk"),(117,"v2"),(150.2,"pre2"),(161.1,"c2"),(183.1,"c3"),(204.6,"out")):
        if t>=a: cur,start=name,a
    return cur,start
def goldlevel(t):
    pts=[(0,0),(28,0),(31,.06),(63,.18),(97,.36),(150,.55),(183,.74),(204,.97),(207,1),(220,0),(999,0)]
    return float(np.interp(t,*zip(*pts)))

# ---------- small props ----------
def star(pn,x,y,r,col=GOLD,n=4,rot=0):
    pn.poly([(x+math.cos(i*math.pi/n+rot)*(r if i%2==0 else r*.3),y+math.sin(i*math.pi/n+rot)*(r if i%2==0 else r*.3)) for i in range(2*n)],fill=col)
def sparkles(img,t,n,area,col=GOLD,size=18,fall=0):
    x0,y0,x1,y1=area
    for i in range(n):
        ph=(t/BEAT/2+rnd(i,1))%1; k=int(t/BEAT/2+rnd(i,1))
        x=lerp(x0,x1,rnd(i+k*31,2)); y=lerp(y0,y1,rnd(i+k*17,3))+fall*ph
        r=size*math.sin(ph*math.pi)*(.5+rnd(i,4))
        if r>2:
            pn=Pen(r*2+4,r*2+4,x,y); star(pn,0,0,r,col); pn.paste(img)
def rain(img,t,u,kind,n=26):
    for i in range(n):
        v=380+rnd(i,2)*380; y=-80+((u*v+rnd(i,3)*900)%(CH+160))
        x=rnd(i,1)*CW
        pn=Pen(110,90,x,y)
        if kind=="bill": pn.rect(-44,-24,44,24,fill=(132,190,120),out=INK,wd=4); pn.oval(0,0,13,16,out=INK,wd=3)
        elif kind=="coin": pn.oval(0,0,26*abs(math.cos(t*4+i))+4,28,fill=GOLD,out=DGOLD,wd=5)
        elif kind=="bread": pn.rect(-36,-20,36,34,fill=(222,170,96),out=INK,wd=4); pn.oval(0,-18,42,24,fill=(222,170,96),out=INK,wd=4); pn.rect(-32,-20,32,0,fill=(222,170,96),r=0)
        pn.paste(img,angle=math.sin(t*2+i)*35)
def record(img,x,y,r,t,night):
    sp=spectrum(t); pn=Pen(r*3.4,r*3.4,x,y)
    for i in range(96):
        a=i/96*TAU+t*.35; v=sp[min(NB-1,int(abs(((i/96)*2)%2-1)*(NB-1)))]
        r0=r*1.08; r1=r0+8+v*r*.55
        pn.line([(math.cos(a)*r0,math.sin(a)*r0),(math.cos(a)*r1,math.sin(a)*r1)],GOLD if i%2 else LGOLD,7)
    pn.oval(0,0,r,r,fill=(24,22,28),out=GOLD,wd=6)
    for k in (.84,.7,.56): pn.oval(0,0,r*k,r*k,out=(66,58,66),wd=3)
    pn.oval(0,0,r*.36,r*.36,fill=GOLD)
    a=t*TAU*.55
    pn.line([(0,0),(math.cos(a)*r*.3,math.sin(a)*r*.3)],INK,6)
    pn.arc(0,0,r*.77,r*.77,math.degrees(a),math.degrees(a)+55,(150,140,160),8)
    pn.paste(img)
def crowd(img,t,col,rim,base,amp=1.0):
    """the audience is the visualiser: heads bounce with the spectrum"""
    sp=spectrum(t); n=24; d=ImageDraw.Draw(img)
    for row,(off,c) in enumerate(((-55,mix(col,rim,.3)),(10,col))):
        for i in range(n):
            x=(i+.5*row+.1)*CW/n; v=sp[int((1-abs(i/(n-1)*2-1))*(NB-1)*.85)]
            r=34+rnd(i,row)*10; y=base+off-v*125*amp-beatpulse(t)*8
            d.ellipse((S(x-r),S(y-r),S(x+r),S(y+r)),fill=c,outline=rim,width=max(1,S(3)))
            d.rounded_rectangle((S(x-r*1.35),S(y+r*.85),S(x+r*1.35),S(max(CH+80,y+r*2.5))),radius=S(26),fill=c,outline=rim,width=max(1,S(3)))
def scribblewave(img,t,y,col,amp=60,wd=5):
    c=int(t*SR); x=AUDIO[max(0,c-700):c+700]
    if len(x)<1400: return
    v=np.convolve(x,np.ones(24)/24,"same")[::7]
    d=ImageDraw.Draw(img)
    d.line([(int(i/(len(v)-1)*W),S(y+float(s)*amp*2.2)) for i,s in enumerate(v)],fill=col,width=max(1,S(wd)),joint="curve")

# ---------- per-line illustration (keyed by line start second) ----------
def prop(img,key,t,u,night):
    """u = seconds since line start; drawn in lower half, centre (CX+250, 760)"""
    ink=WHITE if night else INK; X,Y=CX+260,CH-(360 if night else 300)
    k=back(u/.35); g=ease(u/2.2); bp=beatpulse(t)
    pn=Pen(720,540,X,Y)
    def done(a=0,scale=None): pn.paste(img,angle=a,scale=max(.05,k if scale is None else scale))
    if key=="simple":
        for i in range(3):
            h=ease((u-.3*i)/.4)
            if h>0: pn.rect(-200+i*150,-70*h,-90+i*150,40,fill=[BLUE,GOLD,RED][i],out=ink)
        done()
    elif key=="grow":
        pn.poly([(-90,90),(90,90),(65,200),(-65,200)],fill=(196,110,70),out=ink)
        h=260*ease(u/2.4); pn.line([(0,90),(math.sin(h/50)*18,90-h)],(70,150,80),14)
        for i,(s,hh) in enumerate(((-1,50),(1,95),(-1,150),(1,200))):
            if h>hh: q=ease((h-hh)/50); pn.oval(s*48*q,80-hh,46*q,22*q,fill=(100,180,96),out=ink,wd=4)
        if h>230: star(pn,0,70-h,58*ease((h-230)/30),GOLD,8,t)
        done()
    elif key=="easy":
        pn.line([(-150,-60),(150,120)],RED,30); pn.line([(150,-60),(-150,120)],RED,30)
        if u>1.9: done(-6)
    elif key=="money":
        rain(img,t,u,"bill",18)
    elif key=="facts":
        for i in range(7):
            x=-330+((u*520+i*130)%660); y=-60+math.sin(i*2.1+t*6)*80
            pn.oval(x,y+40,22,17,fill=ink); pn.line([(x+19,y+40),(x+19,y-30),(x+45,y-12)],ink,7)
        done()
    elif key=="records":
        record(img,X,Y,150,t,night); sparkles(img,t,14,(X-300,Y-260,X+300,Y+220),GOLD,26)
    elif key=="talks":
        rain(img,t,u,"coin",22)
    elif key=="ice":
        pn.rect(-150,-120,150,170,fill=(188,226,244),out=BLUE,wd=9,r=24)
        for x0,y0 in ((-110,-80),(60,40),(-40,90)): pn.line([(x0,y0+50),(x0+50,y0)],WHITE,10)
        for i in range(8): pn.poly([(-150+i*40,-120),(-120+i*40,-120),(-135+i*40,-55-rnd(i)*40)],fill=(225,245,255))
        done()
        sparkles(img,t,18,(0,0,CW,CH),(150,200,235),30,60)
    elif key=="awake":
        o=ease((u-1.4)/.5)
        for ex in (-130,130):
            if o<.1: pn.arc(ex,0,90,34,10,170,ink,12)
            else:
                pn.oval(ex,10,100,85*o,fill=WHITE,out=ink,wd=9); pn.oval(ex,10,34*o,38*o,fill=INK); pn.oval(ex+12,-2,9*o,9*o,fill=WHITE)
        done()
    elif key=="bake":
        pn.rect(-180,-100,180,180,fill=(232,120,150),out=ink,wd=9,r=36)
        pn.rect(-120,-30,120,110,fill=(255,170+int(50*bp),60),out=ink,wd=7)
        for i in range(3): pn.oval(-90+i*90,-68,17,17,fill=WHITE,out=ink,wd=4)
        for i in range(3): pn.line([(-70+i*70+math.sin(t*5+i+j)*14,-130-j*24) for j in range(5)],RED,8)
        done()
    elif key=="grass":
        d=ImageDraw.Draw(img)
        for i in range(150):
            x=i*CW/150; h=(60+rnd(i)*120)*ease((u-rnd(i,2)*.6)/.8); sw=math.sin(t*3+i*.4)*18
            d.polygon([(S(x-12),S(CH)),(S(x+sw),S(CH-h)),(S(x+12),S(CH))],fill=mix((66,140,70),GOLD,ease((u-1.8)/.8)*rnd(i,3)*1.6))
    elif key=="tank":
        pn.arc(0,110,220,220,180,360,ink,14)
        for i in range(9):
            a=math.pi*(1+i/8); pn.line([(math.cos(a)*180,110+math.sin(a)*180),(math.cos(a)*208,110+math.sin(a)*208)],ink,8)
        a=math.radians(lerp(300,190,ease(u/2.2))+bp*6)
        pn.line([(0,110),(math.cos(a)*180,110+math.sin(a)*180)],RED,14); pn.oval(0,110,26,26,fill=ink)
        done()
        text(img,"E",X-185,Y+160,70,RED,"big"); text(img,"F",X+185,Y+160,70,ink,"big")
    elif key=="brain":
        z=1+.12*bp
        for i,(x0,y0,r) in enumerate(((-70,-20,82),(20,-65,88),(95,-5,78),(30,50,82),(-60,55,66))):
            pn.oval(x0*z,y0*z,r*z,r*z,fill=(238,150,170),out=ink,wd=7)
        for i in range(7): pn.arc(-70+i*30,-40+(i%3)*50,32,26,i*50,i*50+200,(160,60,100),7)
        done()
    elif key=="same":
        for i in range(6):
            x=-300+i*120; pn.oval(x,-20,40,40,fill=[BLUE,GOLD,RED,(100,180,96),(238,150,170),(150,110,200)][i] if u<2 else (130,130,135),out=ink,wd=6)
            pn.rect(x-42,28,x+42,150,out=ink,fill=(130,130,135) if u>2 else WHITE,r=30)
            pn.arc(x,-12,16,10,10,170,ink,5)
        done()
    elif key=="champagne":
        pn.rect(-60,-40,60,200,fill=(40,100,66),out=ink,wd=7,r=34); pn.rect(-24,-140,24,-20,fill=(40,100,66),out=ink,wd=7)
        pn.rect(-60,40,60,120,fill=GOLD,out=ink,wd=5,r=4)
        fly=clamp((u-1.0)/.7)
        pn.rect(-22+fly*110,-176-fly*85,22+fly*110,-138-fly*85,fill=(190,140,90),out=ink,wd=5)
        if u>1:
            for i in range(26):
                q=(u*1.3+rnd(i))%1; pn.oval((rnd(i,2)-.5)*320*q,-150-q*110+q*q*200,9,9,fill=LGOLD,out=GOLD,wd=3)
        done()
    elif key=="pain":
        pn.oval(0,30,150,150,fill=GOLD,out=ink,wd=9)
        for ex in (-55,55): pn.arc(ex,0,28,26,190,350,INK,12)
        pn.arc(0,55,80,62,10,170,INK,13)
        if u>1:  # crack
            pts=[(25,-122),(-5,-60),(35,-10),(-10,50),(15,110),(-8,178)]
            pn.line(pts[:2+int(clamp((u-1)/.8)*4)],INK,8)
            q=clamp((u-1.6)/.8); pn.oval(-55,45+90*q,13,20,fill=(120,180,240),out=INK,wd=3)
        done(math.sin(t*7)*3)
    elif key=="special":
        text(img,"★",X,Y,260*(1+.1*bp),"gold","big",scale=k,angle=math.sin(u*9)*14*math.exp(-u*.5))
    elif key=="stories":
        for i in range(4):
            q=back((u-i*.45)/.3)
            if q>.05:
                x=-230+i*150; y=-60+(i%2)*130
                pn.rect(x-75*q,y-48*q,x+75*q,y+48*q,fill=WHITE,out=INK,r=30)
                for j in (-1,0,1): pn.oval(x+j*30,y,8,8,fill=BLUE)
        done(scale=1)
    elif key=="red":
        r=ease((u-1.6)/.6)
        figure(img,X,Y+90,1.0,goldlevel(t),"cheek",t,"closed","smile",night)
        for ex in (-52,52):
            q=Pen(80,50,X+ex,Y-88); q.oval(0,0,30,17,fill=RED); q.paste(img,alpha=r)
    elif key=="mislead":
        pn.oval(0,0,140,170,fill=GOLD,out=ink,wd=9)
        for ex in (-52,52): pn.oval(ex,-35,22,16,fill=INK)
        pn.arc(0,35,70,55,15,165,INK,12)
        pn.line([(130,-20),(200,200)],ink,12)
        done(math.sin(u*3)*9)
    elif key=="touch_lose":
        for i in range(34):
            q=clamp(u/2.6); x=(rnd(i)-.5)*260+(rnd(i,3)-.5)*520*q; y=(rnd(i,2)-.5)*260-q*q*120*rnd(i,4)
            pn.rect(x-20,y-20,x+20,y+20,fill=GOLD if i%3 else LGOLD,r=5)
        done()
    elif key=="platter":
        pn.arc(0,90,190,170,180,360,(200,205,215),22); pn.line([(-260,100),(260,100)],(220,224,232),26); pn.oval(0,-90,24,24,fill=(220,224,232))
        done()
        if u>1: rain(img,t,u,"coin",14)
    elif key=="god":
        figure(img,X,Y+110-30*g,1.0,goldlevel(t),"up",t,"closed","smile",night)
        q=Pen(300,90,X,Y-190-30*g); q.oval(0,0,110,28,out=LGOLD,wd=14); q.paste(img)
        sparkles(img,t,16,(X-330,Y-260,X+330,Y+200),LGOLD,30)
    elif key=="float":
        h=130*ease(u/2.2)
        figure(img,X,Y+120-h,1.0,goldlevel(t),"fly",t,"open","flat",night)
        pn.oval(0,235,150-h*.6,18,fill=(0,0,0,120)); pn.paste(img)
        text(img,"6 ft",X+260,Y+200-h/2,54,GOLD)
    elif key=="mistake":
        pn.rect(-170,-160,170,190,fill=WHITE,out=INK,wd=8,r=10)
        for i in range(6):
            y=-100+i*46; pn.line([(-125+j*25,y+math.sin(j*2+i)*9) for j in range(11)],INK,6)
        if u>1.3: pn.line([(-140,30),(-60,110),(150,-130)],GOLD,28)
        done(-4)
    elif key=="bread":
        rain(img,t,u,"bread",20)
    elif key=="above":
        h=150*ease(u/2.0)
        pn.rect(-90,220-h,90,270,fill=GOLD,out=ink,wd=8,r=6); pn.paste(img)
        figure(img,X,Y+220-h-112,.75,goldlevel(t),"stand",t,"closed","smile",night)
    elif key=="love":
        for i in range(16):
            x=(rnd(i)-.5)*640; y=230-((u*150+rnd(i,2)*420)%470); s=20+rnd(i,3)*18
            pn.oval(x-s*.5,y,s*.58,s*.58,fill=RED); pn.oval(x+s*.5,y,s*.58,s*.58,fill=RED); pn.poly([(x-s*1.05,y+s*.22),(x+s*1.05,y+s*.22),(x,y+s*1.45)],fill=RED)
        done(scale=1)
    elif key=="glass":
        figure(img,X,Y+90,.9,goldlevel(t),"reach",t,"open","flat",night)
        q=ease(u/.8); y0=lerp(-800,0,q)
        pn=Pen(720,640,X,Y-10+y0); pn.arc(0,-40,230,230,180,360,(190,230,255),10)
        for x in (-230,230): pn.line([(x,-40),(x,240)],(190,230,255),10)
        pn.line([(-275,245),(275,245)],GOLD,22); pn.line([(-185,-60),(-150,-170)],WHITE,12); pn.paste(img)
    elif key=="hurts":
        a=1+bp*.25
        pn.line([(-300,20),(-150,20),(-110,20-90*a),(-60,20+110*a),(0,20),(120,20),(160,20-50*a),(195,20),(300,20)],RED,13); done(scale=1)
    else: return False
    return True

PROPS={30:"simple",32:"grow",35:"easy",38:"money",40:"facts",43:"records",46:"talks",49:"ice",51:"awake",54:"bake",57:"grass",60:"tank",
 63:"brain",65:"same",68:"champagne",70:"pain",117:"special",120:"stories",122:"red",125:"mislead",128:"touch_lose",130:"platter",133:"god",
 136:"float",139:"mistake",141:"bread",144:"above",147:"love",150:"glass",152:"glass",155:"champagne",158:"hurts"}
GOLDWORDS={"gold","money","bling","midas","god","champagne","special","platter"}
REDWORDS={"no","red","pain","hurt","hurts","fear","restless","haters"}
def clean(w): return "".join(c for c in w.lower() if c.isalpha())

# ---------- lyric layout ----------
@functools.lru_cache(maxsize=256)
def layout(li,face,size,maxw,cy):
    ws=LINES[li]["words"]; main=[i for i,w in enumerate(ws) if not w["bg"]]
    def rows_for(sz):
        f=font(face,S(sz)); sp=sz*.30; rows=[[]]; x=0
        for i in main:
            w=f.getlength(ws[i]["w"].replace('"',""))/U
            if rows[-1] and x+w>maxw: rows.append([]); x=0
            # keep sentences apart: new row when a quote opens late in a row
            if rows[-1] and ws[i]["w"].startswith('"') and x>maxw*.45: rows.append([]); x=0
            rows[-1].append((i,w)); x+=w+sp
        return rows,sp
    rows,sp=rows_for(size)
    while len(rows)>3 and size>40: size=int(size*.9); rows,sp=rows_for(size)
    pos={}; lh=size*1.42
    for r,row in enumerate(rows):
        tw=sum(w for _,w in row)+sp*(len(row)-1); x=CX-tw/2; y=cy+(r-(len(rows)-1)/2)*lh
        for i,w in row: pos[i]=(x+w/2,y,w,r); x+=w+sp
    quotes=[]; cur=None
    for i in main:
        s=ws[i]["w"]
        if s.startswith('"'): cur=[i]
        elif cur is not None: cur.append(i)
        if cur is not None and s.rstrip(",.?!").endswith('"'):
            lead=" ".join(clean(ws[j]["w"]) for j in range(cur[0]))
            me=lead.endswith(("i tell them","i say"))
            quotes.append((tuple(cur),me)); cur=None
    return pos,size,quotes

def bubble(img,pos,ids,me,size,t,t0,night):
    k=back((t-t0)/.22)
    if k<=0: return
    d=ImageDraw.Draw(img)
    rows={}
    for i in ids: rows.setdefault(pos[i][3],[]).append(pos[i])
    for r,(_,it) in enumerate(sorted(rows.items())):
        x0=min(x-w/2 for x,y,w,_ in it)-22; x1=max(x+w/2 for x,y,w,_ in it)+22; y=it[0][1]
        mx=(x0+x1)/2; hw=(x1-x0)/2*k; hh=size*.68*k
        fill=(255,236,170) if me else WHITE; out=DGOLD if me else BLUE
        d.rounded_rectangle((S(mx-hw),S(y-hh),S(mx+hw),S(y+hh)),radius=S(hh*.6),fill=fill,outline=out,width=max(1,S(5)))
        if r==0:
            tx=mx+(hw*.55 if me else -hw*.55); s=1 if me else -1
            d.polygon([(S(tx-18),S(y+hh-4)),(S(tx+22*s),S(y+hh+34)),(S(tx+18),S(y+hh-4))],fill=fill,outline=out)
            d.line([(S(tx-15),S(y+hh-3)),(S(tx+15),S(y+hh-3))],fill=fill,width=max(1,S(8)))

def draw_verse(img,li,t,night):
    ln=LINES[li]; ws=ln["words"]; u=t-ws[0]["s"]
    pos,size,quotes=layout(li,"big",88,1500,330)
    quoted={i:me for ids,me in quotes for i in ids}
    for ids,me in quotes: 
        if t>=ws[ids[0]]["s"]-.03: bubble(img,pos,ids,me,size,t,ws[ids[0]]["s"]-.03,night)
    for i,(x,y,w,r) in pos.items():
        wd=ws[i]; a=t-wd["s"]
        if a<0: continue
        s=wd["w"].replace('"',""); c=clean(s); sing=t<wd["e"]
        k=back(a/.16); sc=lerp(1.35,1,k); ang=(rnd(li*31+i)-.5)*7*(1-ease(a/.5))+(rnd(li+i*7)-.5)*2.4
        ink=INK if (not night or i in quoted) else WHITE
        col=ink; stroke=None; sx=1; dy=0
        if c in GOLDWORDS: col="gold"; stroke=INK
        elif c in REDWORDS: col=RED; stroke=WHITE if (night and i not in quoted) else None
        elif sing: col=BLUE if (not night or i in quoted) else LGOLD
        if c=="slow": sx=1+.35*ease(a/.8)
        if c=="grow": sc*=1+.4*ease(a/.8)
        if c in("laugh","laughin"): dy=math.sin(a*26)*9*math.exp(-a*1.5)
        if c=="above": dy=-40*ease(a/.5)
        if c=="below": dy=34*ease(a/.5)
        if sing: dy-=9
        put(img,sprite(s,"big",S(size),col,stroke),x,y+dy,sc,ang,clamp(a/.05+.4),sx)

def draw_chorus(img,li,t,sec):
    ln=LINES[li]; ws=ln["words"]
    pos,size,_=layout(li,"serif",132,1450,230)
    line=" ".join(clean(w["w"]) for w in ws)
    for i,(x,y,w,r) in pos.items():
        wd=ws[i]; a=t-wd["s"]
        if a<0: continue
        c=clean(wd["w"]); k=ease(a/.35)
        dy=(1-k)*55; dx=-a*14; ang=0; sc=1+.06*math.exp(-a*5); col="gold" if (c in GOLDWORDS or t<wd["e"]) else WHITE
        if c=="fall": dy+=60*ease(a/.6); ang=-14*ease(a/.6)
        if c=="fly": dy-=75*ease(a/.7); ang=10*ease(a/.7)
        if c=="by": dx-=130*ease(a/1.6)
        if c=="still": dx=0
        if c=="high": dy-=45*ease(a/.6)
        put(img,sprite(wd["w"],"serif",S(size),col,NIGHT),x+dx,y+dy,sc,ang,clamp(a/.12))
    # backing vocals: ghostly echoes under the main line
    bgs=[w for w in ws if w["bg"]]
    if bgs:
        f=font("hand",S(76)); tw=sum(f.getlength(w["w"])/U+24 for w in bgs); x=CX-tw/2+210
        for w in bgs:
            wid=f.getlength(w["w"])/U; a=t-w["s"]
            if a>=0:
                for g in (2,1,0):
                    text(img,w["w"],x+wid/2+g*16*ease(a),420+g*14*ease(a)+math.sin(t*3+x)*6,76,(160,190,255),alpha=(1,.4,.2)[g]*clamp(a/.1))
            x+=wid+24

def world(img,t,depth):
    """the ordinary world streams past while he stays still"""
    d=ImageDraw.Draw(img)
    for layer,(speed,col,base) in enumerate(((70,(38,30,58),CH-260),(160,(28,22,46),CH-150))):
        shift=t*speed
        first=int(shift//230)
        for n in range(first,first+int(CW//230)+3):
            x=n*230-shift; h=90+rnd(n,layer)*230; y=base+depth*260
            if y-h>=CH: continue
            d.rectangle((S(x),S(y-h),S(x+170),S(CH)),fill=col)
            for wy in range(3):
                for wx in range(3):
                    if rnd(n*9+wx,wy+layer*5)>.55:
                        d.rectangle((S(x+22+wx*48),S(y-h+22+wy*52),S(x+44+wx*48),S(y-h+48+wy*52)),fill=mix(col,GOLD,.55 if layer else .3))

def chorus_scene(img,li,t,sec,start):
    u=t-start; g=goldlevel(t); dur={"c1":23,"c2":22,"c3":21.5}[sec]; q=ease(u/dur)
    depth={"c1":0,"c2":.35,"c3":.8}[sec]+q*.3
    d=ImageDraw.Draw(img)
    for i in range(90):
        x=(rnd(i)*CW-t*(8+rnd(i,3)*22))%CW; y=rnd(i,2)*CH*.75; r=1.2+rnd(i,4)*2.2
        d.ellipse((S(x-r),S(y-r),S(x+r),S(y+r)),fill=mix((80,70,110),LGOLD,rnd(i,5)))
    if sec!="c3": world(img,t,depth)
    if sec=="c3":  # the whole world, far below
        pn=Pen(1800,420,CX,CH-70); pn.oval(0,120,800,300,fill=(36,70,120),out=(120,170,230),wd=6)
        for i in range(8): pn.oval((rnd(i)*1400-700-t*18+700)%1400-700,-60+rnd(i,2)*130,90+rnd(i,3)*80,28,fill=(70,130,90))
        pn.paste(img)
    words=" ".join(clean(w["w"]) for w in LINES[li]["words"]) if li is not None else ""
    lt=t-LINES[li]["words"][0]["s"] if li is not None else 0
    pose,eyes,mouth="sit","closed","flat"
    if "fall" in words: pose="fly"
    if "midas" in words: pose,eyes="reach","open"
    if "last time" in words: eyes,mouth="wide","o"
    if "guide" in words: pose,eyes="stand","open"
    if sec=="c3" and "high" in words: pose,eyes="up","closed"
    fx,fy=CX,CH-285+math.sin(t*1.7)*16
    if "fall" in words: fy-=110*ease((lt-1.2)/1.2)
    # rings of light on the beat
    ph=((t-B0)/(BEAT*2))%1
    pn=Pen(760,760,fx,fy-80)
    for j in (0,1):
        r=130+((ph+j*.5)%1)*230; pn.oval(0,0,r,r,out=mix((70,52,80),(30,24,48),(ph+j*.5)%1),wd=6)
    pn.paste(img)
    if "midas" in words and lt>1.6:
        r=(lt-1.6)*900
        if r<1400:
            d.ellipse((S(fx+165-r),S(fy-112-r),S(fx+165+r),S(fy-112+r)),outline=GOLD,width=max(1,S(26*(1-r/1400)+3)))
        sparkles(img,t,24,(fx-100,fy-350,fx+500,fy+100),LGOLD,34)
    if "design" in words:
        pn=Pen(900,520,CX,CH-330); k=ease(lt/2)
        for i in range(9): pn.line([(-420+i*105,-240),(-420+i*105,-240+480*k)],(70,100,170),3)
        for j in range(5): pn.line([(-420,-240+j*120),(-420+840*k,-240+j*120)],(70,100,170),3)
        pn.arc(0,-20,230,230,-90,-90+360*k,GOLD,6); pn.paste(img)
    if "pills" in words:
        for i in range(12):
            pn=Pen(100,100,(rnd(i)*CW-lt*90)%CW,480+rnd(i,2)*380)
            pn.line([(-22,0),(0,0)],RED,30); pn.line([(0,0),(22,0)],WHITE,30); pn.paste(img,angle=t*60+i*47)
    if "muses" in words:
        for i in range(6):
            x=fx-120-i*130-lt*160
            if x>-80: figure(img,x,fy+40,.45,0,"reach",t+i,"closed","flat",True)
    figure(img,fx,fy,1.05,g,pose,t,eyes,mouth,True)
    if sec=="c3":
        pn=Pen(340,100,fx,fy-305); pn.oval(0,0,115,28,out=LGOLD,wd=13); pn.paste(img)
        sparkles(img,t,20,(0,0,CW,CH),LGOLD,22,80)
        if "last time" in words and lt>1:
            pn=Pen(400,500,fx,fy-90); k=ease((lt-1)/1.2)
            for pts in (((10,-160),(-20,-90),(25,-40),(-10,20),(20,80),(0,140)),((25,-40),(80,-10),(100,40))):
                pn.line(pts[:max(2,int(len(pts)*k+.5))],INK,7)
            pn.paste(img)
    crowd(img,t,(20,16,36),(110,84,70) if sec!="c3" else (110,130,190),CH+(75 if sec=="c3" else -35+depth*40),.8)

def janken(img,t,li):
    ws=LINES[0]["words"]
    cur=None
    for i,w in enumerate(ws):
        if t>=w["s"]: cur=i
    if cur is None:
        pn=Pen(300,300,CX,CH/2); pn.arc(0,0,90,90,-90,-90+360*t/ws[0]["s"],BLUE,14); pn.paste(img); return
    w=ws[cur]; a=t-w["s"]; k=back(a/.2)
    sz=[280,230,250,230,230,330][cur]
    text(img,w["w"],CX,330 if cur>=3 else CH/2-60,sz,"gold" if cur==5 else INK,"big",scale=lerp(1.8,1,k),angle=(rnd(cur)-.5)*14,stroke=INK if cur==5 else None)
    subs=["Yo!","Okay,","here we go!","rock...","paper...","scissors!"]
    text(img,subs[cur],CX,CH-110 if cur>=3 else CH/2+200,72,BLUE,alpha=ease(a/.15))
    if cur>=3: hand(img,CX,CH-380,["rock","paper","scissors"][cur-3],k,math.sin(a*14)*9*math.exp(-a*3))

def hand(img,x,y,kind,k=1,ang=0,gold=False):
    skin=GOLD if gold else (255,214,170)
    pn=Pen(460,460,x,y)
    def finger(a,b,wd=56): pn.line([a,b],INK,wd+16); pn.line([a,b],skin,wd)
    if kind=="paper":
        for i,(dx,l) in enumerate(((-84,-130),(-28,-165),(28,-160),(84,-125))): finger((dx*.75,30),(dx,l),48)
        finger((-70,80),(-155,0),52)
    if kind=="scissors":
        finger((-20,30),(-90,-165),52); finger((25,30),(80,-165),52)
    pn.oval(0,65,98,92,fill=skin,out=INK,wd=8)
    if kind!="paper":
        n=4 if kind=="rock" else 2
        for i in range(n): pn.oval((-66+i*44) if n==4 else (-20+i*52), -5 if n==4 else 40, 30,36,fill=skin,out=INK,wd=8)
        finger((-70,95),(15,80),44)
    pn.line([(-50,170),(50,170)],INK,8)
    pn.paste(img,angle=ang,scale=max(.05,k))

def doodles(img,t,u):
    """an ordinary morning, then a touch of gold"""
    n=int(u/(BEAT*2))
    items=["sun","clock","cup","house","cloud","book","pencil","cat"]
    spots=[(380,250),(1540,230),(330,800),(1570,800),(960,170),(700,880),(1230,890),(1650,570)]
    for i,(kind,(x,y)) in enumerate(zip(items,spots)):
        a=u-i*BEAT*4
        if a<0: continue
        x=x*CW/1920; y=y*CH/1080
        pn=Pen(320,320,x,y+math.sin(t*2+i)*8)
        gold=u>15.5+i*.55
        c=GOLD if gold else (WHITE); o=DGOLD if gold else BLUE
        if kind=="sun":
            pn.oval(0,0,55,55,fill=c if gold else (255,220,110),out=o)
            for j in range(10): q=j/10*TAU+(0 if gold else t*.6); pn.line([(math.cos(q)*75,math.sin(q)*75),(math.cos(q)*105,math.sin(q)*105)],o,9)
        elif kind=="clock":
            pn.oval(0,0,100,100,fill=c,out=o,wd=10); q=(t*2 if not gold else 2)
            pn.line([(0,0),(math.cos(q)*70,math.sin(q)*70)],o,9); pn.line([(0,0),(math.cos(q/12)*45,math.sin(q/12)*45)],o,11)
        elif kind=="cup":
            pn.rect(-65,-30,55,85,fill=c,out=o,r=20); pn.arc(60,20,32,30,-90,90,o,9)
            if not gold:
                for j in (-30,15): pn.line([(j+math.sin(t*4+m+j)*9,-55-m*16) for m in range(5)],o,6)
        elif kind=="house":
            pn.rect(-80,-10,80,100,fill=c,out=o,r=4); pn.poly([(-105,-10),(0,-100),(105,-10)],fill=c,out=o,wd=8); pn.rect(-22,40,22,100,out=o,r=3)
        elif kind=="cloud":
            for dx,dy,r in ((-70,15,45),(0,-10,65),(70,18,42),(0,30,48)): pn.oval(dx,dy,r+7,r+7,fill=o)
            for dx,dy,r in ((-70,15,45),(0,-10,65),(70,18,42),(0,30,48)): pn.oval(dx,dy,r,r,fill=c)
        elif kind=="book":
            pn.poly([(0,-40),(-110,-65),(-110,60),(0,85)],fill=c,out=o); pn.poly([(0,-40),(110,-65),(110,60),(0,85)],fill=c,out=o)
        elif kind=="pencil":
            pn.line([(-100,60),(70,-50)],o,54); pn.line([(-100,60),(70,-50)],c if gold else (255,200,60),38); pn.poly([(58,-68),(130,-90),(88,-26)],fill=c,out=o)
        else:
            pn.oval(0,30,80,68,fill=c,out=o); pn.poly([(-72,0),(-66,-72),(-22,-32)],fill=c,out=o); pn.poly([(72,0),(66,-72),(22,-32)],fill=c,out=o)
            for dx in (-28,28): pn.arc(dx,22,13,8,10,170,o,7)
        pn.paste(img,scale=max(.05,back(a/.3)*(1+.05*beatpulse(t))))

# ---------- frame ----------
def current_line(t):
    cur=None
    for i,l in enumerate(LINES):
        if t>=l["words"][0]["s"]-.06 and t<l["end"]+.9: cur=i
    return cur

def scene(t):
    sec,start=section(t); li=current_line(t); g=goldlevel(t)
    night = sec in ("c1","c2","c3","brk","v2","pre2")
    img=bg("paper" if sec in ("jp","intro","v1","pre","out") else ("warm" if sec=="brk" else "night"))
    if sec=="jp":
        janken(img,t,li)
    elif sec=="intro":
        u=t-start
        doodles(img,t,u)
        figure(img,CX,CH-235,1.1,0 if t<27.5 else ease((t-27.5)/2)*.06,"reach" if t>26.5 else "stand",t,"closed" if (t%3.1)<.12 else "open","smile")
        scribblewave(img,t,CH-75,BLUE,70,6)
        a=t-10.9
        if a>0 and t<27.2:
            f=ease(a/.25)*(1-ease((t-26.6)/.6))
            d=ImageDraw.Draw(img); k=back(a/.3)
            d.rounded_rectangle((S(CX-600*k),S(CH/2-200),S(CX+600*k),S(CH/2)),radius=S(30),fill=PAPER,outline=INK,width=S(6)) if f>.5 else None
            text(img,"MY ORDINARY LIFE",CX,CH/2-135,84,INK,"big",f,lerp(1.4,1,k))
            text(img,"The Living Tombstone",CX,CH/2-42,66,BLUE,alpha=f)
        if t>27.5: sparkles(img,t,14,(CX+80,CH-500,CX+380,CH-200),GOLD,30)
    elif sec in ("v1","pre","v2","pre2"):
        key=PROPS.get(int(LINES[li]["words"][0]["s"]+.6)) if li is not None else None
        if key is None and li is not None:
            s=LINES[li]["words"][0]["s"]; key=PROPS.get(min(PROPS,key=lambda k:abs(k+1-s)))
        if night:
            # spotlight and audience
            pn=Pen(900,CH,CX-430,CH/2); pn.poly([(-60,-CH/2),(60,-CH/2),(300,CH/2),(-300,CH/2)],fill=(255,220,140,26)); pn.paste(img)
        else:
            if g>.02: sparkles(img,t,int(g*40),(0,0,CW,CH),GOLD,22)
            scribblewave(img,t,CH-60,BLUE,55,5)
        solo=key in ("red","god","float","above","glass")
        if li is not None and key:
            prop(img,key,t,t-LINES[li]["words"][0]["s"],night)
        if not solo:
            pose={"easy":"stand","simple":"stand","money":"up","talks":"up","bread":"up","champagne":"up","brain":"cheek","facts":"reach","records":"reach","grow":"reach"}.get(key,"stand")
            mouth="flat" if key in("same","tank","hurts","brain") else "smile"
            figure(img,CX-430,CH-240,1.0,g,pose,t,"closed" if (t%2.7)<.12 else "open",mouth,night)
        if night: crowd(img,t,(24,18,38),(120,92,52),CH-5,.55)
        if li is not None: draw_verse(img,li,t,night)
    elif sec=="brk":
        u=t-start
        record(img,CX,CH/2-30,240+beatpulse(t)*10,t,True)
        q=ease(u/1.0)
        figure(img,CX-650,CH-270,.9,g,"up" if int((t-B0)/BEAT/4)%2 else "fly",t,"closed","smile",True)
        figure(img,CX+650,CH-270,.9,g,"fly" if int((t-B0)/BEAT/4)%2 else "up",t,"closed","smile",True)
        sparkles(img,t,36,(0,0,CW,CH),LGOLD,26,60)
        crowd(img,t,(30,20,26),(190,140,60),CH-20,1.1)
    elif sec in ("c1","c2","c3"):
        chorus_scene(img,li,t,sec,start)
        if li is not None: draw_chorus(img,li,t,sec)
    else:  # outro: the gold flakes away
        u=t-start
        figure(img,CX,CH-330,1.15,g,"stand",t if t<216 else 216,"closed" if u<12 else "open","flat" if t<222 else "smile")
        d=ImageDraw.Draw(img)
        for i in range(130):
            born=207+rnd(i)*11.5; a=t-born
            if 0<a<6:
                x=CX+(rnd(i,2)-.5)*200+math.sin(a*2+i)*40+(rnd(i,3)-.5)*260*a
                y=CH-500+(born-207)*30+120*a*a*.5+rnd(i,4)*60
                r=9+rnd(i,5)*12; q=a*3+i
                if y<CH+20: d.polygon([(S(x+math.cos(q+j*TAU/4)*r),S(y+math.sin(q+j*TAU/4)*r*.6)) for j in range(4)],fill=GOLD,outline=DGOLD)
        scribblewave(img,t,CH-75,BLUE,70,6)
        if 217<t<224.5:
            n=int((t-217)/(BEAT*4))%3
            hand(img,CX+480,CH-430,["rock","paper","scissors"][n],back(((t-217)%(BEAT*4))/.25))
        if t>219:
            f=ease((t-219)/1.0)
            text(img,"MY ORDINARY LIFE",CX,220,104,INK,"big",f)
            text(img,"The Living Tombstone",CX,340,72,BLUE,alpha=f)
            text(img,"samples music from Nichijou",CX,420,48,INK,alpha=f*.8)
    return img

CUTS=[8.2,30,73.7,96.8,117,161.1,183.1,204.6]
def frame(t):
    img=scene(t)
    for c in CUTS:  # liquid-gold wipe
        if c-.34<t<c+.34:
            q=(t-(c-.34))/.68
            lead=lerp(-200,CW+200,ease(q*2)); trail=lerp(-200,CW+200,ease(q*2-1))
            ys=range(-20,int(CH)+40,40)
            wav=lambda x,ph:[(S(x+math.sin(y/95+ph+t*9)*55+y*.12-CH*.06),S(y)) for y in ys]
            d=ImageDraw.Draw(img)
            d.polygon(wav(trail,0)+wav(lead,2)[::-1],fill=GOLD)
            d.line(wav(lead,2),fill=LGOLD,width=max(1,S(20))); d.line(wav(trail,0),fill=DGOLD,width=max(1,S(20)))
    fade=min(clamp(t/.8),clamp((DUR-t)/2.0))
    if fade<.999: img=img.point(lambda v:int(v*fade))
    return img

# ---------- output ----------
SEG=8.0
def render_segment(i,path):
    n0=int(round(i*SEG*FPS)); n1=min(int(round((i+1)*SEG*FPS)),int(math.ceil(DUR*FPS)))
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-",
         "-c:v","libx264","-preset","medium","-crf",str(A.crf),"-pix_fmt","yuv420p","-threads","2",path+".part.mp4"]
    p_=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for n in range(n0,n1): p_.stdin.write(frame(n/FPS).tobytes())
    p_.stdin.close()
    if p_.wait(): sys.exit("ffmpeg failed")
    os.replace(path+".part.mp4",path)

def main():
    if not os.path.exists(A.song): sys.exit(f"Song not found: {A.song}  (use --song)")
    load_audio()
    tmp=os.path.join(os.path.dirname(os.path.abspath(A.out)),f"render_tmp_{W}x{H}_{FPS}")
    seg=lambda i:os.path.join(tmp,f"seg{i:03d}.mp4")
    if A.stills:
        for s in A.stills.split(","): frame(float(s)).save(f"still_{float(s):07.2f}.png")
        return
    if A.segment is not None: return render_segment(A.segment,seg(A.segment))
    os.makedirs(tmp,exist_ok=True)
    total=int(math.ceil(DUR/SEG-1e-6))
    todo=[i for i in range(total) if not os.path.exists(seg(i))]
    done=total-len(todo); running=[]; import time; t0=time.time(); first=done
    print(f"{total} segments, {A.jobs} at a time (finished ones are reused if you restart)",flush=True)
    while todo or running:
        while todo and len(running)<A.jobs:
            i=todo.pop(0); running.append(subprocess.Popen([sys.executable,os.path.abspath(__file__)]+sys.argv[1:]+["--segment",str(i)]))
        time.sleep(1)
        for pr in running[:]:
            if pr.poll() is not None:
                running.remove(pr)
                if pr.returncode: sys.exit("A segment failed; see the message above.")
                done+=1; eta=(time.time()-t0)/(done-first)*(total-done)/60
                print(f"{done}/{total} done, about {eta:.0f} min left",flush=True)
    lst=os.path.join(tmp,"list.txt")
    open(lst,"w").write("".join(f"file 'seg{i:03d}.mp4'\n" for i in range(total)))
    subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",lst,"-i",A.song,"-map","0:v","-map","1:a",
                    "-c:v","copy","-c:a","aac","-b:a","192k","-t",f"{DUR:.3f}","-movflags","+faststart",A.out],check=True)
    print("Finished:",A.out)
main()
