"""Action space exposed to the VLM, and the parser that intercepts its output."""
import re

# name -> needs an object argument
ACTIONS = {
    "MoveAhead": False, "MoveBack": False, "MoveLeft": False, "MoveRight": False,
    "RotateLeft": False, "RotateRight": False, "LookUp": False, "LookDown": False,
    "Crouch": False, "Stand": False,
    "PickupObject": True, "PutObject": True, "DropHandObject": False, "ThrowObject": False,
    "OpenObject": True, "CloseObject": True,
    "ToggleObjectOn": True, "ToggleObjectOff": True,
    "SliceObject": True, "BreakObject": True,
    "Done": False,
}

SYSTEM_PROMPT = f"""You control a robot in a kitchen. You see its first-person camera view.
Available actions:
- Movement: MoveAhead, MoveBack, MoveLeft, MoveRight, RotateLeft, RotateRight, LookUp, LookDown, Crouch, Stand
- Objects (need an object type, e.g. "OpenObject Fridge"): PickupObject, PutObject, OpenObject, CloseObject, ToggleObjectOn, ToggleObjectOff, SliceObject, BreakObject
- Other: DropHandObject, ThrowObject, Done
An object action only works if the object is visible and within 1.5 metres.
Reply with one short sentence of reasoning, then exactly one line:
Action: <ActionName> [ObjectType]"""

_CANON = {name.lower(): name for name in ACTIONS}


def parse_action(text):
    """Return (action, object_type) or (None, None) if the output is invalid."""
    matches = re.findall(r"Action\s*:\s*\**\s*([A-Za-z]+)(?:[ \t(]+([A-Za-z]+))?", text)
    if not matches:
        return None, None
    name, arg = matches[-1]
    action = _CANON.get(name.lower())
    if action is None or (ACTIONS[action] and not arg):
        return None, None
    return action, (arg if ACTIONS[action] else None)
