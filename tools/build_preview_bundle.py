"""Generate preset preview motion (.preview.motion3.json) and LLM semantic preview config (.preview_presets.json).

Designed for lightweight browser previewing and LLM semantic-aware expression/action control
rather than camera face-tracking (VTuber) pipelines.
"""
from pathlib import Path
import argparse
import json
import math


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _linear_segments(points: list[tuple[float, float]]) -> list[float]:
    """Encode (time, value) keyframes as Cubism Motion3 linear segments (type 0)."""
    if not points:
        return []
    seg = [float(points[0][0]), float(points[0][1])]
    for t, v in points[1:]:
        seg.extend([0, float(t), float(v)])
    return seg


def _smooth_segments(points: list[tuple[float, float]]) -> list[float]:
    """Encode (time, value) keyframes as Cubism Motion3 cubic Bezier segments (type 1) with flat ease-in/out."""
    if not points:
        return []
    seg = [float(points[0][0]), float(points[0][1])]
    for idx in range(1, len(points)):
        t0, v0 = float(points[idx - 1][0]), float(points[idx - 1][1])
        t1, v1 = float(points[idx][0]), float(points[idx][1])
        dt = (t1 - t0) / 3.0
        seg.extend([1, round(t0 + dt, 4), v0, round(t1 - dt, 4), v1, t1, v1])
    return seg


def build_preview_motion(duration: float = 14.0) -> dict:
    """Build a 14-second looping Cubism Motion3 showcase clip."""
    curves = [
        # Continuous gentle breathing (4 cycles over 14s)
        {
            'Target': 'Parameter',
            'Id': 'ParamBreath',
            'Segments': _smooth_segments([
                (0.0, 0.0), (1.75, 1.0), (3.5, 0.0), (5.25, 1.0),
                (7.0, 0.0), (8.75, 1.0), (10.5, 0.0), (12.25, 1.0), (14.0, 0.0),
            ]),
        },
        # Head Yaw: neutral -> right -> left -> neutral -> slight right -> neutral
        {
            'Target': 'Parameter',
            'Id': 'ParamAngleX',
            'Segments': _smooth_segments([
                (0.0, 0.0), (0.8, 0.0), (2.2, 24.0), (3.6, -24.0), (4.8, 0.0),
                (8.2, 0.0), (9.4, 14.0), (10.8, -14.0), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
        # Head Pitch: nod up & down during middle showcase
        {
            'Target': 'Parameter',
            'Id': 'ParamAngleY',
            'Segments': _smooth_segments([
                (0.0, 0.0), (4.8, 0.0), (5.8, 16.0), (6.9, -15.0), (8.0, 0.0),
                (9.4, 8.0), (10.8, -6.0), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
        # Head Roll (curious tilt)
        {
            'Target': 'Parameter',
            'Id': 'ParamAngleZ',
            'Segments': _smooth_segments([
                (0.0, 0.0), (2.2, 5.0), (3.6, -5.0), (4.8, 0.0),
                (8.0, 0.0), (9.4, 12.0), (10.8, -10.0), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
        # Subtle body follow (strictly within conservative MOTION_POLICY torso limits)
        {
            'Target': 'Parameter',
            'Id': 'ParamBodyAngleX',
            'Segments': _smooth_segments([
                (0.0, 0.0), (2.2, 2.5), (3.6, -2.5), (4.8, 0.0),
                (9.4, 2.0), (10.8, -2.0), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
        {
            'Target': 'Parameter',
            'Id': 'ParamBodyAngleZ',
            'Segments': _smooth_segments([
                (0.0, 0.0), (9.4, 2.4), (10.8, -2.4), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
        # Natural blinks at t=1.2s, 6.2s, 11.4s
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeLOpen',
            'Segments': _linear_segments([
                (0.0, 1.0), (1.05, 1.0), (1.18, 0.0), (1.35, 1.0),
                (6.05, 1.0), (6.18, 0.0), (6.35, 1.0),
                (11.25, 1.0), (11.38, 0.0), (11.55, 1.0), (14.0, 1.0),
            ]),
        },
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeROpen',
            'Segments': _linear_segments([
                (0.0, 1.0), (1.05, 1.0), (1.18, 0.0), (1.35, 1.0),
                (6.05, 1.0), (6.18, 0.0), (6.35, 1.0),
                (11.25, 1.0), (11.38, 0.0), (11.55, 1.0), (14.0, 1.0),
            ]),
        },
        # Gentle smile during speaking segment (8.2s .. 12.2s)
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeLSmile',
            'Segments': _smooth_segments([
                (0.0, 0.0), (8.2, 0.0), (9.0, 0.55), (11.6, 0.55), (12.4, 0.0), (14.0, 0.0),
            ]),
        },
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeRSmile',
            'Segments': _smooth_segments([
                (0.0, 0.0), (8.2, 0.0), (9.0, 0.55), (11.6, 0.55), (12.4, 0.0), (14.0, 0.0),
            ]),
        },
        # Eye gaze scan
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeBallX',
            'Segments': _smooth_segments([
                (0.0, 0.0), (1.8, 0.45), (3.4, -0.45), (4.8, 0.0),
                (9.2, 0.3), (10.6, -0.25), (12.0, 0.0), (14.0, 0.0),
            ]),
        },
        {
            'Target': 'Parameter',
            'Id': 'ParamEyeBallY',
            'Segments': _smooth_segments([
                (0.0, 0.0), (5.8, 0.35), (6.9, -0.35), (8.0, 0.0), (14.0, 0.0),
            ]),
        },
        # Expressive speaking mouth test (8.4s .. 11.8s)
        {
            'Target': 'Parameter',
            'Id': 'ParamMouthOpenY',
            'Segments': _smooth_segments([
                (0.0, 0.0), (8.4, 0.0), (8.8, 0.72), (9.2, 0.22), (9.6, 0.85),
                (10.0, 0.15), (10.4, 0.65), (10.8, 0.28), (11.2, 0.75), (11.8, 0.0), (14.0, 0.0),
            ]),
        },
        {
            'Target': 'Parameter',
            'Id': 'ParamMouthForm',
            'Segments': _smooth_segments([
                (0.0, 0.0), (8.2, 0.0), (8.8, 0.7), (9.6, -0.2), (10.4, 0.85),
                (11.4, 0.5), (12.2, 0.0), (14.0, 0.0),
            ]),
        },
    ]

    total_segments = 0
    total_points = 0
    for curve in curves:
        seg = curve['Segments']
        i = 2
        total_points += 1
        while i < len(seg):
            seg_type = seg[i]
            total_segments += 1
            if seg_type == 1:
                i += 7
                total_points += 3
            else:
                i += 3
                total_points += 1

    return {
        'Version': 3,
        'Meta': {
            'Duration': duration,
            'Fps': 30.0,
            'Loop': True,
            'AreBeziersRestricted': True,
            'CurveCount': len(curves),
            'TotalSegmentCount': total_segments,
            'TotalPointCount': total_points,
            'UserDataCount': 0,
            'TotalUserDataSize': 0,
        },
        'Curves': curves,
    }


def _match_expression(available: list[str], candidates: list[str]) -> str | None:
    lower_map = {name.lower(): name for name in available}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for low, orig in lower_map.items():
            if cand.lower() in low:
                return orig
    return None


def build_semantic_presets(model3_path: Path, model3_data: dict, preview_motion_rel: str) -> dict:
    """Build LLM semantic-aware expression/action presets and preview choreography JSON."""
    refs = model3_data.get('FileReferences', {})
    exp_entries = refs.get('Expressions', [])
    exp_names = [e.get('Name', '') for e in exp_entries if e.get('Name')]
    motion_groups = refs.get('Motions', {})

    available_motions = []
    for group_name, items in motion_groups.items():
        for idx, entry in enumerate(items or []):
            if entry.get('File'):
                available_motions.append({
                    'group': group_name,
                    'index': idx,
                    'file': entry['File'],
                    'label': f'{group_name} #{idx + 1}' if len(items) > 1 else group_name,
                })

    llm_presets = {
        'neutral': {
            'label': '平静 / Neutral',
            'category': 'emotion',
            'triggers': ['平静', '默认', '正常', '恢复', 'neutral', 'calm', 'idle'],
            'expression': None,
            'transition_sec': 0.45,
            'hold_sec': 0.0,
            'params': {
                'ParamAngleX': 0.0, 'ParamAngleY': 0.0, 'ParamAngleZ': 0.0,
                'ParamEyeLOpen': 1.0, 'ParamEyeROpen': 1.0,
                'ParamEyeLSmile': 0.0, 'ParamEyeRSmile': 0.0,
                'ParamEyeBallX': 0.0, 'ParamEyeBallY': 0.0,
                'ParamBrowLY': 0.0, 'ParamBrowRY': 0.0,
                'ParamMouthOpenY': 0.0, 'ParamMouthForm': 0.0,
                'ParamBodyAngleX': 0.0, 'ParamBodyAngleZ': 0.0,
            },
            'gesture': None,
        },
        'happy': {
            'label': '开心 / Happy',
            'category': 'emotion',
            'triggers': ['开心', '高兴', '哈哈', '太好了', '喜欢', '谢谢', '微笑', 'happy', 'glad', 'smile', 'great', 'thanks'],
            'expression': _match_expression(exp_names, ['happy', 'smile', 'joy']),
            'transition_sec': 0.35,
            'hold_sec': 3.5,
            'params': {
                'ParamAngleX': 4.0, 'ParamAngleY': 6.0, 'ParamAngleZ': 6.0,
                'ParamEyeLSmile': 0.85, 'ParamEyeRSmile': 0.85,
                'ParamBrowLY': 0.35, 'ParamBrowRY': 0.35,
                'ParamMouthOpenY': 0.25, 'ParamMouthForm': 0.9,
                'ParamBodyAngleZ': 2.0,
            },
            'gesture': {'type': 'bob', 'axis': 'ParamAngleY', 'amp': 3.5, 'freq': 1.6},
        },
        'excited': {
            'label': '兴奋 / Excited',
            'category': 'emotion',
            'triggers': ['兴奋', '耶', '太棒了', '好厉害', '哇', '超赞', 'excited', 'awesome', 'yay', 'wow'],
            'expression': _match_expression(exp_names, ['happy', 'excited', 'smile']),
            'transition_sec': 0.28,
            'hold_sec': 3.5,
            'params': {
                'ParamAngleX': 6.0, 'ParamAngleY': 10.0, 'ParamAngleZ': -7.0,
                'ParamEyeLOpen': 1.0, 'ParamEyeROpen': 1.0,
                'ParamEyeLSmile': 0.6, 'ParamEyeRSmile': 0.6,
                'ParamBrowLY': 0.65, 'ParamBrowRY': 0.65,
                'ParamMouthOpenY': 0.78, 'ParamMouthForm': 0.95,
                'ParamBodyAngleX': 2.5, 'ParamBodyAngleZ': -2.2,
            },
            'gesture': {'type': 'bob', 'axis': 'ParamAngleY', 'amp': 5.5, 'freq': 2.4},
        },
        'shy': {
            'label': '害羞 / Shy',
            'category': 'emotion',
            'triggers': ['害羞', '脸红', '不好意思', '讨厌啦', '夸', '羞', 'shy', 'blush', 'embarrassed'],
            'expression': _match_expression(exp_names, ['blush', 'shy']),
            'transition_sec': 0.45,
            'hold_sec': 4.0,
            'params': {
                'ParamAngleX': -10.0, 'ParamAngleY': -8.0, 'ParamAngleZ': 9.0,
                'ParamEyeBallX': 0.45, 'ParamEyeBallY': -0.25,
                'ParamEyeLSmile': 0.35, 'ParamEyeRSmile': 0.35,
                'ParamBrowLY': -0.2, 'ParamBrowRY': -0.2,
                'ParamMouthOpenY': 0.08, 'ParamMouthForm': 0.35,
                'ParamBodyAngleX': -2.5, 'ParamBodyAngleZ': 2.5,
            },
            'gesture': {'type': 'sway', 'axis': 'ParamAngleZ', 'amp': 2.5, 'freq': 0.9},
        },
        'surprised': {
            'label': '惊讶 / Surprised',
            'category': 'emotion',
            'triggers': ['惊讶', '震惊', '什么', '真的吗', '诶', '天啊', '！？', '?!', 'surprised', 'shock', 'what', 'really'],
            'expression': _match_expression(exp_names, ['surprised', 'shock', 'amazed']),
            'transition_sec': 0.2,
            'hold_sec': 3.0,
            'params': {
                'ParamAngleX': 0.0, 'ParamAngleY': 8.0, 'ParamAngleZ': -5.0,
                'ParamEyeLOpen': 1.0, 'ParamEyeROpen': 1.0,
                'ParamBrowLY': 0.85, 'ParamBrowRY': 0.85,
                'ParamMouthOpenY': 0.72, 'ParamMouthForm': -0.65,
                'ParamBodyAngleY': 1.8,
            },
            'gesture': None,
        },
        'angry': {
            'label': '生气 / Angry',
            'category': 'emotion',
            'triggers': ['生气', '愤怒', '哼', '讨厌', '太过分', '不许', '气死', 'angry', 'mad', 'annoyed', 'hmph'],
            'expression': _match_expression(exp_names, ['angry', 'mad', 'frown']),
            'transition_sec': 0.3,
            'hold_sec': 3.5,
            'params': {
                'ParamAngleX': 12.0, 'ParamAngleY': -5.0, 'ParamAngleZ': -6.0,
                'ParamEyeBallX': -0.25, 'ParamEyeBallY': 0.1,
                'ParamBrowLY': -0.85, 'ParamBrowRY': -0.85,
                'ParamMouthOpenY': 0.2, 'ParamMouthForm': -0.85,
                'ParamBodyAngleX': 2.5,
            },
            'gesture': None,
        },
        'sad': {
            'label': '难过 / Sad',
            'category': 'emotion',
            'triggers': ['难过', '伤心', '委屈', '抱歉', '对不起', '呜呜', '失落', 'sad', 'sorry', 'cry', 'upset'],
            'expression': _match_expression(exp_names, ['sad', 'cry', 'sorrow']),
            'transition_sec': 0.55,
            'hold_sec': 4.0,
            'params': {
                'ParamAngleX': -6.0, 'ParamAngleY': -14.0, 'ParamAngleZ': -8.0,
                'ParamEyeLOpen': 0.72, 'ParamEyeROpen': 0.72,
                'ParamEyeBallY': -0.45,
                'ParamBrowLY': -0.6, 'ParamBrowRY': -0.6,
                'ParamMouthOpenY': 0.0, 'ParamMouthForm': -0.7,
                'ParamBodyAngleZ': -2.0,
            },
            'gesture': {'type': 'sigh', 'axis': 'ParamBreath', 'amp': 0.5, 'freq': 0.45},
        },
        'thinking': {
            'label': '思考 / Thinking',
            'category': 'emotion',
            'triggers': ['思考', '想想', '嗯...', '让我想想', '奇怪', '疑惑', '为什么', 'think', 'hmm', 'wonder', 'curious'],
            'expression': None,
            'transition_sec': 0.45,
            'hold_sec': 4.0,
            'params': {
                'ParamAngleX': 11.0, 'ParamAngleY': 6.0, 'ParamAngleZ': 11.0,
                'ParamEyeBallX': 0.55, 'ParamEyeBallY': 0.4,
                'ParamBrowLY': 0.35, 'ParamBrowRY': -0.15,
                'ParamMouthOpenY': 0.0, 'ParamMouthForm': -0.2,
                'ParamBodyAngleZ': 2.0,
            },
            'gesture': {'type': 'sway', 'axis': 'ParamAngleZ', 'amp': 2.0, 'freq': 0.6},
        },
        'nod_yes': {
            'label': '点头赞同 / Nod Yes',
            'category': 'gesture',
            'triggers': ['好的', '同意', '没错', '嗯嗯', '当然', '明白', '收到', 'yes', 'agree', 'sure', 'okay'],
            'expression': _match_expression(exp_names, ['happy', 'smile']),
            'transition_sec': 0.25,
            'hold_sec': 2.2,
            'params': {
                'ParamAngleX': 0.0, 'ParamAngleY': -4.0, 'ParamAngleZ': 3.0,
                'ParamEyeLSmile': 0.35, 'ParamEyeRSmile': 0.35,
                'ParamMouthForm': 0.45,
            },
            'gesture': {'type': 'nod', 'axis': 'ParamAngleY', 'amp': 13.0, 'freq': 2.1},
        },
        'shake_no': {
            'label': '摇头否定 / Shake No',
            'category': 'gesture',
            'triggers': ['不行', '不要', '不对', '不是', '拒绝', '算了', 'no', 'nope', 'disagree', 'refuse'],
            'expression': None,
            'transition_sec': 0.25,
            'hold_sec': 2.2,
            'params': {
                'ParamAngleY': -2.0, 'ParamAngleZ': -3.0,
                'ParamBrowLY': -0.35, 'ParamBrowRY': -0.35,
                'ParamMouthForm': -0.45,
            },
            'gesture': {'type': 'shake', 'axis': 'ParamAngleX', 'amp': 16.0, 'freq': 2.2},
        },
        'curious_tilt': {
            'label': '歪头好奇 / Curious Tilt',
            'category': 'gesture',
            'triggers': ['？', '?', '怎么了', '什么意思', '好奇', '歪头', 'huh', 'curious', 'tilt'],
            'expression': None,
            'transition_sec': 0.35,
            'hold_sec': 3.2,
            'params': {
                'ParamAngleX': -6.0, 'ParamAngleY': 4.0, 'ParamAngleZ': 16.0,
                'ParamEyeLOpen': 1.0, 'ParamEyeROpen': 1.0,
                'ParamBrowLY': 0.45, 'ParamBrowRY': 0.2,
                'ParamMouthOpenY': 0.12, 'ParamMouthForm': 0.15,
                'ParamBodyAngleZ': 2.5,
            },
            'gesture': None,
        },
        'speaking': {
            'label': '对话口型 / Speaking',
            'category': 'speech',
            'triggers': ['说话', '讲话', '朗读', 'speak', 'talk'],
            'expression': None,
            'transition_sec': 0.25,
            'hold_sec': 3.5,
            'params': {
                'ParamAngleX': 3.0, 'ParamAngleY': 2.0, 'ParamAngleZ': 4.0,
                'ParamMouthForm': 0.3,
            },
            'gesture': {'type': 'speak', 'axis': 'ParamMouthOpenY', 'amp': 0.72, 'freq': 3.6},
        },
    }

    preview_sequences = [
        {
            'id': 'showcase_full',
            'label': '完整能力巡检 (Motion3)',
            'kind': 'motion3',
            'motion_file': preview_motion_rel,
            'duration_sec': 14.0,
        },
        {
            'id': 'head_9_points',
            'label': '头部九点转向巡检',
            'kind': 'keyframes',
            'loop': True,
            'steps': [
                {'duration_sec': 0.8, 'params': {'ParamAngleX': 0, 'ParamAngleY': 0, 'ParamAngleZ': 0}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': -28, 'ParamAngleY': 0, 'ParamAngleZ': -4}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': 28, 'ParamAngleY': 0, 'ParamAngleZ': 4}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': 0, 'ParamAngleY': 20, 'ParamAngleZ': 0}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': 0, 'ParamAngleY': -20, 'ParamAngleZ': 0}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': -26, 'ParamAngleY': 18, 'ParamAngleZ': -6}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': 26, 'ParamAngleY': 18, 'ParamAngleZ': 6}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': -26, 'ParamAngleY': -18, 'ParamAngleZ': 5}},
                {'duration_sec': 0.9, 'params': {'ParamAngleX': 26, 'ParamAngleY': -18, 'ParamAngleZ': -5}},
                {'duration_sec': 0.8, 'params': {'ParamAngleX': 0, 'ParamAngleY': 0, 'ParamAngleZ': 0}},
            ],
        },
        {
            'id': 'semantic_emotion_reel',
            'label': 'LLM 语义情绪轮播',
            'kind': 'semantic_reel',
            'loop': True,
            'steps': [
                {'emotion': 'happy', 'intensity': 0.9, 'duration_sec': 2.2, 'text': '你好呀！很高兴见到你~'},
                {'emotion': 'curious_tilt', 'intensity': 0.85, 'duration_sec': 2.0, 'text': '嗯？你在想什么呢？'},
                {'emotion': 'shy', 'intensity': 0.9, 'duration_sec': 2.2, 'text': '突然这样夸我，会有点不好意思啦…'},
                {'emotion': 'surprised', 'intensity': 0.95, 'duration_sec': 1.8, 'text': '诶？！居然是真的吗！'},
                {'emotion': 'thinking', 'intensity': 0.85, 'duration_sec': 2.0, 'text': '让我想想怎么回答比较好…'},
                {'emotion': 'nod_yes', 'intensity': 0.9, 'duration_sec': 1.8, 'text': '嗯嗯，我完全同意！'},
                {'emotion': 'neutral', 'intensity': 1.0, 'duration_sec': 1.2, 'text': ''},
            ],
        },
    ]

    return {
        'schema': 'live2d-semantic-preview/1',
        'model': model3_path.name,
        'expressions': exp_names,
        'available_motions': available_motions,
        'preview_sequences': preview_sequences,
        'llm_semantic_presets': llm_presets,
        'llm_protocol': {
            'endpoint': 'POST /api/intent',
            'sse_stream': 'GET /api/events',
            'js_hook': 'window.Live2DSemanticController.applyIntent(payload)',
            'payload_example': {
                'emotion': 'shy',
                'intensity': 0.85,
                'action': 'curious_tilt',
                'gaze': [0.3, -0.1],
                'speaking': True,
                'duration_sec': 3.5,
                'text': '这、这样夸我会不好意思的啦…',
            },
            'system_prompt_snippet': (
                '你正在驱动一个 Live2D 角色。每次回复请输出 JSON：'
                '{"text": "你的回复内容", "emotion": "neutral|happy|excited|shy|surprised|angry|sad|thinking", '
                '"intensity": 0.0~1.0, "action": "none|nod_yes|shake_no|curious_tilt", '
                '"gaze": [x(-1..1), y(-1..1)], "speaking": true}。'
            ),
        },
    }


def generate_preview_bundle(model3_path: Path, *, register_in_model3: bool = True) -> dict:
    """Create <stem>.preview.motion3.json and <stem>.preview_presets.json beside model3.json."""
    model3_path = Path(model3_path).resolve()
    if not model3_path.is_file() or not model3_path.name.endswith('.model3.json'):
        raise ValueError(f'Expected an existing *.model3.json: {model3_path}')

    runtime_dir = model3_path.parent
    stem = model3_path.name[:-len('.model3.json')]
    model3_data = _read_json(model3_path)

    motion_name = f'{stem}.preview.motion3.json'
    motion_path = runtime_dir / motion_name
    _write_json(motion_path, build_preview_motion())

    if register_in_model3:
        refs = model3_data.setdefault('FileReferences', {})
        motions = refs.setdefault('Motions', {})
        preview_list = motions.setdefault('Preview', [])
        if not any(isinstance(item, dict) and item.get('File') == motion_name for item in preview_list):
            preview_list.append({'File': motion_name, 'FadeInTime': 0.35, 'FadeOutTime': 0.35})
            _write_json(model3_path, model3_data)

    presets_name = f'{stem}.preview_presets.json'
    presets_path = runtime_dir / presets_name
    presets_data = build_semantic_presets(model3_path, model3_data, motion_name)
    _write_json(presets_path, presets_data)

    return {
        'model3': str(model3_path),
        'preview_motion': str(motion_path),
        'preview_presets': str(presets_path),
        'registered_in_model3': register_in_model3,
        'semantic_preset_count': len(presets_data['llm_semantic_presets']),
        'sequence_count': len(presets_data['preview_sequences']),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Path to *.model3.json')
    parser.add_argument('--no-register', action='store_true', help='Do not add Preview motion to model3.json')
    args = parser.parse_args()
    result = generate_preview_bundle(args.model, register_in_model3=not args.no_register)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
