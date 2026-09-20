"""The joint set the lifting model predicts.

MediaPipe emits 33 landmarks; the robot has degrees of freedom for far fewer.
The lifting model predicts exactly the joints the retargeting engine reads,
which keeps the model small and avoids spending capacity on face detail that
cannot reach the robot.

`CMU_SOURCE` maps each joint onto the CMU skeleton. ASF names a joint after
the distal end of its bone, so `lfemur` is the knee and `lclavicle` is the
shoulder.
"""

from __future__ import annotations

# Order matters: it is the model's output layout and is mirrored in
# web/src/pose/lifting.ts.
JOINT_NAMES: list[str] = [
    "nose",
    "leftShoulder",
    "rightShoulder",
    "leftElbow",
    "rightElbow",
    "leftWrist",
    "rightWrist",
    "leftHip",
    "rightHip",
    "leftKnee",
    "rightKnee",
    "leftAnkle",
    "rightAnkle",
    "leftHeel",
    "rightHeel",
    "leftFootIndex",
    "rightFootIndex",
]

NUM_JOINTS = len(JOINT_NAMES)

CMU_SOURCE: dict[str, str] = {
    "nose": "head",
    "leftShoulder": "lclavicle",
    "rightShoulder": "rclavicle",
    "leftElbow": "lhumerus",
    "rightElbow": "rhumerus",
    "leftWrist": "lwrist",
    "rightWrist": "rwrist",
    "leftHip": "lhipjoint",
    "rightHip": "rhipjoint",
    "leftKnee": "lfemur",
    "rightKnee": "rfemur",
    "leftAnkle": "ltibia",
    "rightAnkle": "rtibia",
    "leftHeel": "lfoot",
    "rightHeel": "rfoot",
    "leftFootIndex": "ltoes",
    "rightFootIndex": "rtoes",
}

# Index into MediaPipe's 33-landmark output for each joint above.
MEDIAPIPE_INDEX: dict[str, int] = {
    "nose": 0,
    "leftShoulder": 11,
    "rightShoulder": 12,
    "leftElbow": 13,
    "rightElbow": 14,
    "leftWrist": 15,
    "rightWrist": 16,
    "leftHip": 23,
    "rightHip": 24,
    "leftKnee": 25,
    "rightKnee": 26,
    "leftAnkle": 27,
    "rightAnkle": 28,
    "leftHeel": 29,
    "rightHeel": 30,
    "leftFootIndex": 31,
    "rightFootIndex": 32,
}

LEFT_HIP = JOINT_NAMES.index("leftHip")
RIGHT_HIP = JOINT_NAMES.index("rightHip")
LEFT_SHOULDER = JOINT_NAMES.index("leftShoulder")
RIGHT_SHOULDER = JOINT_NAMES.index("rightShoulder")
