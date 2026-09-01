"""tennisstroke - tennis stroke classification and 2D body tracking from a single video.

    python -m tennisstroke.run match.mp4 --handedness right

Three types out - forehand, backhand, serve - plus `unclassified`, which is a real answer and not a
failure: it means no body axis was measurable, and the tool would rather say so than pick.

THERE IS NO MODEL TO TRAIN AND NO WEIGHTS TO DOWNLOAD FOR THE CLASSIFIER. It is a set of rules over
kinematic features measured from the 2D skeleton, and every threshold in config/thresholds.json sits
in a measured empty gap between two populations, with the numbers and the sample recorded in the file
next to the value. Two public models do the perception: RTMPose for the skeleton and RT-DETR-L for the
racket and ball.

The rules, in one line each:

    serve      the dominant wrist goes above the head AND the other arm went up first (the toss).
               The toss arm is the discriminator - a high forehand is overhead too.
    forehand   the racket was on the player's dominant side of his own body midline at contact.
    backhand   it was on the other side.

WHY THE RACKET AND NOT THE WRIST. Both were measured. On the racket the two populations separate
cleanly (forehands +0.49 to +2.03 trunk lengths, backhands -0.49 to -1.38); on the wrist backhands
read only -0.003 to -0.32, and 15 of 37 strokes flip label when the measurement window moves two
frames. The wrist is the fallback when no racket was detected, and the output always records which
one decided via side_offset_source.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
