"""AI2-THOR wrapper. Rewards and success come only from simulator metadata."""
import math
import random

from ai2thor.controller import Controller
from PIL import Image

from actions import ACTIONS
from config import Config


class ThorPickupEnv:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        kwargs = dict(
            agentMode="default", scene=cfg.scene,
            gridSize=cfg.grid_size, snapToGrid=True, rotateStepDegrees=90,
            visibilityDistance=cfg.visibility_distance,
            width=cfg.image_size, height=cfg.image_size,
        )
        if cfg.headless:
            from ai2thor.platform import CloudRendering
            kwargs["platform"] = CloudRendering
            kwargs["gpu_device"] = cfg.render_gpu
        self.controller = Controller(**kwargs)

    # ---------- metadata helpers ----------
    @property
    def meta(self):
        return self.controller.last_event.metadata

    def observation(self):
        return Image.fromarray(self.controller.last_event.frame.copy())

    def _targets(self):
        return [o for o in self.meta["objects"] if o["objectType"].startswith(self.cfg.target_type)]

    def _distance(self):
        a = self.meta["agent"]["position"]
        return min(math.hypot(o["position"]["x"] - a["x"], o["position"]["z"] - a["z"])
                   for o in self._targets())

    def target_visible(self):
        return any(o["visible"] for o in self._targets())

    def success(self):
        return any(o["objectType"].startswith(self.cfg.target_type)
                   for o in self.meta["inventoryObjects"])

    def holding(self):
        return [o["objectType"] for o in self.meta["inventoryObjects"]]

    # ---------- episode ----------
    def reset(self, seed, radius=None):
        """Random start pose. radius limits the start distance from the bread."""
        rng = random.Random(seed)
        self.controller.reset(scene=self.cfg.scene)
        positions = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
        bread = self._targets()[0]["position"]
        dist = lambda p: math.hypot(p["x"] - bread["x"], p["z"] - bread["z"])
        positions = sorted(positions, key=lambda p: (p["x"], p["z"]))
        if radius is not None:
            near = [p for p in positions if dist(p) <= radius]
            positions = near or sorted(positions, key=dist)[:5]
        for _ in range(20):
            event = self.controller.step(
                action="Teleport", position=rng.choice(positions),
                rotation=dict(x=0, y=rng.choice([0, 90, 180, 270]), z=0),
                horizon=0, standing=True,
            )
            if event.metadata["lastActionSuccess"]:
                break
        self.steps = 0
        self.seen = self.target_visible()
        self.prev_dist = self._distance()
        return self.observation()

    def _execute(self, action, obj_type):
        """Run one parsed action. Returns (ok, message)."""
        kwargs = {}
        if ACTIONS[action]:
            # The model names a type; we pick the nearest VISIBLE instance of it.
            visible = [o for o in self.meta["objects"]
                       if o["visible"] and o["objectType"].lower() == obj_type.lower()]
            if not visible:
                return False, f"no visible {obj_type}"
            kwargs["objectId"] = min(visible, key=lambda o: o["distance"])["objectId"]
        event = self.controller.step(action=action, **kwargs)
        ok = event.metadata["lastActionSuccess"]
        return ok, "ok" if ok else event.metadata["errorMessage"].split("\n")[0][:80]

    def step(self, action, obj_type):
        """Returns (obs, reward, done, info)."""
        cfg = self.cfg
        self.steps += 1
        if action is None:
            ok, msg = False, "could not parse action"
        elif action == "Done":
            ok, msg = True, "ok"
        else:
            try:
                ok, msg = self._execute(action, obj_type)
            except (ValueError, TypeError) as e:
                ok, msg = False, str(e)[:80]

        success = self.success()
        reward = cfg.r_success if success else 0.0
        if cfg.shaping:
            reward += cfg.r_step + (0.0 if ok else cfg.r_fail)
            if not self.seen and self.target_visible():
                reward += cfg.r_first_seen
            d = self._distance()
            reward += cfg.r_progress * (self.prev_dist - d)
            self.prev_dist = d
        self.seen = self.seen or self.target_visible()

        done = success or action == "Done" or self.steps >= cfg.max_steps
        info = dict(ok=ok, message=msg, success=success, seen=self.seen)
        return self.observation(), reward, done, info

    def close(self):
        self.controller.stop()


if __name__ == "__main__":
    # Sanity check without the VLM: a scripted oracle should be able to pick up the bread.
    env = ThorPickupEnv(Config())
    for seed in range(50):
        env.reset(seed, radius=1.0)
        for turn in ["LookDown", None, "RotateLeft", "RotateLeft", "RotateLeft"]:
            if turn:
                env.step(turn, None)
            _, reward, _, info = env.step("PickupObject", "Bread")
            if info["success"]:
                print(f"OK: bread picked up (seed {seed}, reward {reward:.2f})")
                break
        if env.success():
            break
    else:
        print("Oracle failed: check the scene and object types.")
    env.close()