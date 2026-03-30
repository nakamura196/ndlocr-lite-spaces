# Patch gradio_client bug: additionalProperties: True (bool) causes TypeError/APIInfoParseError
import gradio_client.utils as _gc_utils
_orig_j2p = _gc_utils._json_schema_to_python_type
def _patched_j2p(schema, defs):
    if not isinstance(schema, dict):
        return "any"
    return _orig_j2p(schema, defs)
_gc_utils._json_schema_to_python_type = _patched_j2p

import gradio as gr
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
import json
import tempfile
import os
from pathlib import Path

import ocr as _ocr_module
from ocr import RecogLine, process_cascade, process_detector, get_detector, get_recognizer
from reading_order.xy_cut.eval import eval_xml
from ndl_parser import convert_to_xml_string3

# Resolve model/config directories relative to the installed ocr module
BASE_DIR = Path(_ocr_module.__file__).resolve().parent


class Args:
    det_weights = str(BASE_DIR / "model" / "deim-s-1024x1024.onnx")
    det_classes = str(BASE_DIR / "config" / "ndl.yaml")
    det_score_threshold = 0.2
    det_conf_threshold = 0.25
    det_iou_threshold = 0.2
    rec_weights = str(BASE_DIR / "model" / "parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx")
    rec_weights30 = str(BASE_DIR / "model" / "parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx")
    rec_weights50 = str(BASE_DIR / "model" / "parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx")
    rec_classes = str(BASE_DIR / "config" / "NDLmoji.yaml")
    device = "cpu"


_models = {}


def get_models():
    if not _models:
        args = Args()
        _models["detector"] = get_detector(args)
        _models["rec100"] = get_recognizer(args)
        _models["rec30"] = get_recognizer(args, weights_path=args.rec_weights30)
        _models["rec50"] = get_recognizer(args, weights_path=args.rec_weights50)
    return _models


def run_ocr(image):
    if image is None:
        return None, "", "", {}

    models = get_models()
    detector = models["detector"]
    recognizer30 = models["rec30"]
    recognizer50 = models["rec50"]
    recognizer100 = models["rec100"]

    img = np.array(image.convert("RGB"))
    img_h, img_w = img.shape[:2]
    imgname = "input.jpg"

    with tempfile.TemporaryDirectory() as tmpdir:
        # Detection with visualization
        detections, classeslist = process_detector(detector, imgname, img, tmpdir, issaveimg=True)

        # Build result object for reading order
        resultobj = [dict(), dict()]
        resultobj[0][0] = []
        for i in range(17):
            resultobj[1][i] = []

        for det in detections:
            xmin, ymin, xmax, ymax = det["box"]
            conf = det["confidence"]
            char_count = det["pred_char_count"]
            if det["class_index"] == 0:
                resultobj[0][0].append([xmin, ymin, xmax, ymax])
            resultobj[1][det["class_index"]].append([xmin, ymin, xmax, ymax, conf, char_count])

        xmlstr = convert_to_xml_string3(img_w, img_h, imgname, classeslist, resultobj)
        xmlstr = "<OCRDATASET>" + xmlstr + "</OCRDATASET>"
        root = ET.fromstring(xmlstr)
        eval_xml(root, logger=None)

        # Collect LINE regions
        alllineobj = []
        tatelinecnt = 0
        alllinecnt = 0
        for idx, lineobj in enumerate(root.findall(".//LINE")):
            xmin = int(lineobj.get("X"))
            ymin = int(lineobj.get("Y"))
            line_w = int(lineobj.get("WIDTH"))
            line_h = int(lineobj.get("HEIGHT"))
            try:
                pred_char_cnt = float(lineobj.get("PRED_CHAR_CNT"))
            except Exception:
                pred_char_cnt = 100.0
            if line_h > line_w:
                tatelinecnt += 1
            alllinecnt += 1
            lineimg = img[ymin:ymin + line_h, xmin:xmin + line_w, :]
            alllineobj.append(RecogLine(lineimg, idx, pred_char_cnt))

        # Recognition
        resultlinesall = process_cascade(
            alllineobj, recognizer30, recognizer50, recognizer100, is_cascade=True
        )

        # Build outputs
        resjsonarray = []
        for idx, lineobj in enumerate(root.findall(".//LINE")):
            lineobj.set("STRING", resultlinesall[idx])
            xmin = int(lineobj.get("X"))
            ymin = int(lineobj.get("Y"))
            line_w = int(lineobj.get("WIDTH"))
            line_h = int(lineobj.get("HEIGHT"))
            try:
                conf = float(lineobj.get("CONF"))
            except Exception:
                conf = 0.0
            resjsonarray.append({
                "boundingBox": [
                    [xmin, ymin],
                    [xmin, ymin + line_h],
                    [xmin + line_w, ymin],
                    [xmin + line_w, ymin + line_h],
                ],
                "id": idx,
                "isVertical": str(line_h > line_w).lower(),
                "text": resultlinesall[idx],
                "isTextline": "true",
                "confidence": conf,
            })

        json_obj = {
            "contents": [resjsonarray],
            "imginfo": {"img_width": img_w, "img_height": img_h, "img_name": imgname},
        }

        alltextlist = ["\n".join(resultlinesall)]
        if alllinecnt > 0 and tatelinecnt / alllinecnt > 0.5:
            alltextlist = alltextlist[::-1]
        text_output = "\n".join(alltextlist)

        xml_output = (
            "<OCRDATASET>"
            + ET.tostring(root.find("PAGE"), encoding="unicode")
            + "</OCRDATASET>"
        )

        # Visualization image
        viz_path = os.path.join(tmpdir, f"viz_{imgname}")
        if os.path.exists(viz_path):
            viz_image = Image.open(viz_path).copy()
        else:
            viz_image = image

        return viz_image, text_output, xml_output, json_obj


demo = gr.Interface(
    fn=run_ocr,
    inputs=gr.Image(type="pil", label="入力画像"),
    outputs=[
        gr.Image(type="pil", label="レイアウト認識結果"),
        gr.Textbox(label="テキスト", lines=10),
        gr.Textbox(label="XML", lines=10),
        gr.JSON(label="JSON"),
    ],
    title="NDLOCR-Lite",
    description=(
        "国立国会図書館が開発した軽量OCR。"
        "図書・雑誌のデジタル化画像からテキストデータを作成します。"
        "GPUなしで動作します。"
    ),
    article=(
        "<p style='text-align: center'>"
        "本アプリは <a href='https://github.com/ndl-lab/ndlocr-lite'>NDLOCR-Lite</a>"
        "（CC BY 4.0、国立国会図書館）を使用しています。"
        "</p>"
    ),
    examples=[
        ["examples/digidepo_2531162_0024.jpg"],
        ["examples/digidepo_3048008_0025.jpg"],
    ],
    flagging_mode="never",
)

demo.launch(show_error=True, server_name="0.0.0.0", server_port=7860, ssr_mode=False)
