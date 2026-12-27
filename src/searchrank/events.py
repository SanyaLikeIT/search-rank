"""Anonymous demo events and seeded user-level experiments."""

import math
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from scipy.stats import chisquare, norm

from .common import SEED, digest


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: UUID = Field(default_factory=uuid4)
    request_id: UUID
    session_id: UUID
    user_id: UUID
    action: Literal["search", "impression", "click", "add_to_cart", "purchase"]
    position: int = Field(default=0, ge=0, le=100)
    product_id: str = Field(default="", pattern=r"^[a-zA-Z0-9_-]{0,80}$")
    version: str = Field(pattern="^[0-9a-f]{64}$")
    variant: Literal["A", "B"]
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    simulated: bool = False
    results: int = Field(default=0, ge=0, le=100)
    query_hash: str = Field(default="", pattern="^([a-f0-9]{64})?$")

    @model_validator(mode="after")
    def check_position(self):
        if self.action != "search" and (not self.product_id or not self.position):
            raise ValueError("A product and position are required")
        return self


def assign(user_id: UUID, experiment: str) -> str:
    return "AB"[int(digest([str(user_id), experiment, SEED])[:8], 16) % 2]


def plan(mde: float = 0.02, baseline: float = 0.2, power: float = 0.8, alpha: float = 0.05) -> dict:
    if not 0 < baseline < baseline + mde < 1:
        raise ValueError("Invalid effect")
    p = baseline + mde / 2
    z = norm.ppf(1 - alpha / 2)
    per_arm = math.ceil(
        (
            (
                z * math.sqrt(2 * p * (1 - p))
                + norm.ppf(power)
                * math.sqrt(baseline * (1 - baseline) + (baseline + mde) * (1 - baseline - mde))
            )
            / mde
        )
        ** 2
    )
    return dict(
        mde=mde,
        baseline=baseline,
        power=power,
        alpha=alpha,
        per_arm=per_arm,
        primary="share of randomized users with a click",
    )


def contrast(counts: list[int], clicks: list[int]) -> dict:
    a, b = counts
    p, q = clicks[0] / a, clicks[1] / b
    se = math.sqrt(p * (1 - p) / a + q * (1 - q) / b)
    pooled = sum(clicks) / (a + b)
    null = math.sqrt(pooled * (1 - pooled) * (1 / a + 1 / b))
    return dict(
        n=counts,
        rates=[p, q],
        delta=q - p,
        ci95=[q - p - 1.96 * se, q - p + 1.96 * se],
        srm_p=float(chisquare(counts).pvalue),
        p_value=float(2 * norm.sf(abs(q - p) / null)) if null else 1.0,
    )


def simulate(n: int, effect: float):
    rng = np.random.default_rng(SEED)

    def uid():
        return UUID(bytes=rng.bytes(16))

    for i in range(n):
        user = UUID(int=i + 1)
        variant = assign(user, "simulated")
        session = uid()
        now = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=i * 120)
        clicked = rng.random() < 0.2 + effect * (variant == "B")
        rank = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])) if clicked else 0
        for attempt in range(1 + int(rng.random() < 0.12)):
            common = dict(
                user_id=user,
                session_id=session,
                request_id=uid(),
                variant=variant,
                version=digest(["synthetic", effect]),
                simulated=True,
            )
            now += timedelta(seconds=30)
            count = 0 if not clicked and rng.random() < 0.1 else 3
            yield Event(
                **common,
                event_id=uid(),
                action="search",
                timestamp=now,
                query_hash=digest([i, attempt]),
                results=count,
            )
            for pos in range(1, count + 1):
                args = dict(common, position=pos, product_id=f"F{pos}")
                yield Event(**args, event_id=uid(), action="impression", timestamp=now)
                if pos == rank and not attempt:
                    for delay, action in enumerate(("click", "add_to_cart", "purchase"), 1):
                        if delay > 1 and rng.random() > 0.35:
                            break
                        yield Event(
                            **args,
                            event_id=uid(),
                            action=action,
                            timestamp=now + timedelta(seconds=delay),
                        )


def summarize(events) -> dict:
    seen = set()
    sessions = {}
    funnel = {}
    arms = {}
    users = {}
    searches = empty = reform = 0
    population = None
    for e in events:
        if e.event_id in seen:
            continue
        seen.add(e.event_id)
        if population is None:
            population = (e.simulated, e.version)
        if population != (e.simulated, e.version):
            raise ValueError("Mixed populations")
        if arms.setdefault(e.user_id, e.variant) != e.variant:
            raise ValueError("Unstable assignment")
        key = e.user_id, e.session_id
        if e.action == "search":
            searches += 1
            empty += e.results == 0
            previous = sessions.get(key)
            if (
                previous
                and 0 <= (e.timestamp - previous.timestamp).total_seconds() <= 300
                and e.query_hash != previous.query_hash
            ):
                reform += 1
            sessions[key] = e
            users.setdefault(e.user_id, False)
        else:
            row = funnel.setdefault((key, e.request_id, e.product_id, e.position), {})
            row[e.action] = min(e.timestamp, row.get(e.action, e.timestamp))
    steps = ["impression", "click", "add_to_cart", "purchase"]
    by_pos = {}
    totals = [0] * 4
    clicked = set()
    for (key, _, _, pos), row in funnel.items():
        prev = row.get("impression")
        if prev is None or key not in sessions:
            continue
        bucket = by_pos.setdefault(pos, [0, 0])
        for i, k in enumerate(steps):
            if k not in row or not prev <= row[k] <= row["impression"] + timedelta(minutes=30):
                break
            prev = row[k]
            totals[i] += 1
            if i < 2:
                bucket[i] += 1
            if i == 1:
                clicked.add(key)
                users[key[0]] = True
    counts = [sum(arms[u] == a for u in users) for a in "AB"]
    positives = [sum(arms[u] == a and c for u, c in users.items()) for a in "AB"]
    return dict(
        searches=searches,
        zero_rate=empty / max(1, searches),
        reformulation_rate=reform / max(1, searches),
        session_click_rate=len(clicked) / max(1, len(sessions)),
        funnel=dict(zip(steps, totals, strict=True)),
        ctr={k: c / n for k, (n, c) in by_pos.items()},
        test=contrast(counts, positives) if min(counts) > 0 else None,
    )


def experiment() -> dict:
    design = plan()
    n = 2 * design["per_arm"] + 500
    return dict(
        simulated=True,
        seed=SEED,
        plan=design,
        aa=summarize(simulate(n, 0)),
        ab=summarize(simulate(n, design["mde"])),
    )
