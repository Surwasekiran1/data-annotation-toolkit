"""Bounding-box dataset interchange; unsupported geometry is rejected."""
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from collections import Counter

@dataclass(frozen=True)
class Box:
    label: str
    x: float
    y: float
    w: float
    h: float

@dataclass
class Image:
    name: str
    width: int
    height: int
    boxes: list

def dimensions(w,h):
    w,h=int(w),int(h)
    if w<=0 or h<=0: raise ValueError("Positive image dimensions required")
    return w,h

def parse(text, fmt, name="image.jpg", width=100, height=100, classes=None):
    if fmt=="yolo":
        w,h=dimensions(width,height)
        boxes=[]
        for line in text.splitlines():
            if not line.strip(): continue
            c,x,y,bw,bh=map(float,line.split())
            if not math.isfinite(c) or c<0 or not c.is_integer(): raise ValueError("Invalid class ID")
            c=int(c)
            if classes is not None and c>=len(classes): raise ValueError("Unknown class ID")
            boxes.append(Box(str(c) if classes is None else classes[c],(x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h))
        return [Image(name,w,h,boxes)]
    if fmt=="coco":
        data=json.loads(text)
        cats={c["id"]:c["name"] for c in data["categories"]}
        images={}
        for i in data["images"]:
            if i["id"] in images: raise ValueError("Duplicate image ID")
            images[i["id"]]=Image(i["file_name"],*dimensions(i["width"],i["height"]),[])
        for a in data["annotations"]:
            if a.get("segmentation") or a.get("keypoints") or a.get("iscrowd"): raise ValueError("Only plain bounding boxes supported")
            if a["image_id"] not in images:
                raise KeyError(f"unknown image_id {a['image_id']!r}")
            if a["category_id"] not in cats:
                raise KeyError(f"unknown category_id {a['category_id']!r}")
            images[a["image_id"]].boxes.append(Box(cats[a["category_id"]],*map(float,a["bbox"])))
        return list(images.values())
    if fmt not in ("cvat","voc"): raise ValueError("Unknown format")
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper(): raise ValueError("XML declarations not supported")
    root=ET.fromstring(text)
    if fmt=="cvat":
        if root.tag!="annotations" or next(root.iter("track"), None) is not None: raise ValueError("Expected CVAT image annotations")
        result=[]
        for i in root.findall("image"):
            boxes=[]
            for b in i:
                if b.tag!="box": raise ValueError("Unsupported CVAT geometry")
                x,y,X,Y=map(float,[b.attrib[k] for k in ("xtl","ytl","xbr","ybr")])
                boxes.append(Box(b.attrib["label"],x,y,X-x,Y-y))
            result.append(Image(i.attrib["name"],*dimensions(i.attrib["width"],i.attrib["height"]),boxes))
        return result
    if root.tag!="annotation": raise ValueError("Expected VOC annotation")
    w,h=dimensions(root.findtext("size/width"),root.findtext("size/height"))
    boxes=[]
    for o in root.findall("object"):
        x,y,X,Y=map(float,[o.findtext("bndbox/"+k) for k in ("xmin","ymin","xmax","ymax")])
        boxes.append(Box(o.findtext("name"),x-1,y-1,X-x+1,Y-y+1))
    return [Image(root.findtext("filename") or name,w,h,boxes)]

def validate(images):
    counts=Counter()
    findings=[]
    total=0
    for i in images:
        seen=set()
        if not i.boxes: findings.append({"image":i.name,"issue":"empty image"})
        for n,b in enumerate(i.boxes):
            total+=1
            counts[b.label]+=1
            if not b.label or not all(map(math.isfinite,(b.x,b.y,b.w,b.h))) or not (b.x>=0 and b.y>=0 and b.w>0 and b.h>0 and b.x+b.w<=i.width+1e-8 and b.y+b.h<=i.height+1e-8):
                findings.append({"image":i.name,"box":n,"issue":"invalid box"})
            if b in seen: findings.append({"image":i.name,"box":n,"issue":"duplicate box"})
            seen.add(b)
    return {"images":len(images),"boxes":total,"classes":dict(counts),"findings":findings}

def export(images,fmt):
    if any(f["issue"]=="invalid box" for f in validate(images)["findings"]): raise ValueError("Fix invalid boxes before conversion")
    labels=sorted({b.label for i in images for b in i.boxes})
    ids={v:k for k,v in enumerate(labels)}
    if fmt=="coco":
        return json.dumps({"images":[{"id":n,"file_name":i.name,"width":i.width,"height":i.height} for n,i in enumerate(images)],"categories":[{"id":n,"name":v} for n,v in enumerate(labels)],"annotations":[{"id":k,"image_id":n,"category_id":ids[b.label],"bbox":[b.x,b.y,b.w,b.h],"area":b.w*b.h,"iscrowd":0} for k,(n,b) in enumerate((n,b) for n,i in enumerate(images) for b in i.boxes)]},indent=2)
    if fmt=="cvat":
        root=ET.Element("annotations")
        for n,i in enumerate(images):
            node=ET.SubElement(root,"image",id=str(n),name=i.name,width=str(i.width),height=str(i.height))
            for b in i.boxes: ET.SubElement(node,"box",label=b.label,xtl=str(b.x),ytl=str(b.y),xbr=str(b.x+b.w),ybr=str(b.y+b.h))
        return ET.tostring(root,encoding="unicode")
    if fmt not in ("yolo","voc"): raise ValueError("Unknown format")
    if len(images)!=1: raise ValueError("YOLO and VOC export require one image")
    i=images[0]
    if fmt=="yolo":
        return json.dumps({"classes":labels,"filename":i.name,"width":i.width,"height":i.height,"labels":"".join(f"{ids[b.label]} {(b.x+b.w/2)/i.width:.12g} {(b.y+b.h/2)/i.height:.12g} {b.w/i.width:.12g} {b.h/i.height:.12g}\\n" for b in i.boxes).replace("\\n","\n")},indent=2)
    root=ET.Element("annotation")
    ET.SubElement(root,"filename").text=i.name
    size=ET.SubElement(root,"size")
    ET.SubElement(size,"width").text=str(i.width)
    ET.SubElement(size,"height").text=str(i.height)
    for b in i.boxes:
        o=ET.SubElement(root,"object")
        ET.SubElement(o,"name").text=b.label
        box=ET.SubElement(o,"bndbox")
        for k,v in zip(("xmin","ymin","xmax","ymax"),(math.floor(b.x)+1,math.floor(b.y)+1,math.ceil(b.x+b.w),math.ceil(b.y+b.h))): ET.SubElement(box,k).text=str(v)
    return ET.tostring(root,encoding="unicode")
