from enum import Enum


class PrimitiveType(str, Enum):
    BRANCH = "branch"
    CONTOUR = "contour"
    AREA = "area"


class ExecutionRole(str, Enum):
    REQUIRED = "required"
    ALTERNATIVE = "alternative"
    OPTIONAL = "optional"


class MotionDirection(str, Enum):
    FORWARD = "forward"
    REVERSE = "reverse"
    UNSPECIFIED = "unspecified"
