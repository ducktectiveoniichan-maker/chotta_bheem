"""Structured outputs for every stage that answers in JSON.

Field order is reasoning order: models write fields in sequence, so a field
that must be thought through first (candidates, anchor checks) comes first.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Score = Literal[0, 1, 2, 3]


# Stage 1: the frame -------------------------------------------------------------


class FarField(BaseModel):
    field: str = Field(description="A discipline far from the premise's own.")
    bridge: str = Field(description="The shared structure that makes the parallel exact, in one sentence.")
    fit: Score = Field(description="How exactly the structure maps, 0 to 3.")
    distance: Score = Field(description="How far the field sits from the premise's own discipline, 0 to 3.")


class Frame(BaseModel):
    language: str = Field(description="Language the premise is written in, named in English.")
    kind: Literal["claim", "question", "decision", "idea", "situation", "creative"]
    subject: str = Field(description="Who has to live with the answer.")
    proposition: str = Field(description="One sentence that can be argued for or against.")
    native_field: str
    native_frame: str = Field(description="How the native field normally treats the proposition.")
    rival_position: str = Field(description="The strongest position against the whole proposition.")
    rival_holder: str = Field(description="Who holds the rival position most credibly.")
    far_candidates: list[FarField]
    stakes_hint: list[str] = Field(description="Up to five players with something riding on the answer.")


# Stage 2: the nine columns --------------------------------------------------------


class Candidate(BaseModel):
    idea: str
    p: float = Field(description="Probability a typical expert in this position would offer it, 0 to 1.")


class Stake(BaseModel):
    player: str = Field(description="A specific role or entity, never 'society' or 'people'.")
    how: str = Field(description="The mechanism by which they gain or pay.")
    order: Literal[1, 2] = Field(description="1: touched directly. 2: touched through someone else's reaction.")


class ColumnReport(BaseModel):
    candidates: list[Candidate]
    chosen: int = Field(description="Index into candidates, counting from 0, of the one developed below.")
    claim: str = Field(description="The chosen insight in two to four plain, concrete sentences.")
    anchors: list[str] = Field(description="Checkable facts or cases the claim relies on, zero to three.")
    gains: list[Stake] = Field(description="Up to two players who win if the claim holds.")
    pays: list[Stake] = Field(description="Up to two players who lose if the claim holds.")


# Stage 3a: the causal review --------------------------------------------------------


class AnchorCheck(BaseModel):
    node: str
    anchor: str
    status: Literal["solid", "shaky", "false"]


class Judgment(BaseModel):
    node: str
    verdict: Literal["keep", "cut"]
    cut_reason: Literal["none", "false", "misleading", "empty", "duplicate"]
    duplicate_of: str = Field(description="Id of the stronger claim this one repeats, or empty.")
    truth: Score
    surprise: Score
    weight: Score
    direction: Literal["for", "against", "reframe"]
    gist: str = Field(description="The claim in one sharp sentence, corrected if an anchor was shaky.")


class Link(BaseModel):
    a: str
    b: str
    bridge: str = Field(description="The idea that carries a reader from one claim to the other.")
    strength: Literal[1, 2, 3]


class CausalReview(BaseModel):
    anchor_checks: list[AnchorCheck]
    judgments: list[Judgment]
    links: list[Link]
    hinge: str = Field(description="The one assumption the answer rests on; if it fails, the answer flips.")
    peak: str = Field(description="Id of the most arresting claim that is also true.")


# Stage 3b: the stakes review --------------------------------------------------------


class Player(BaseModel):
    player: str
    order: Literal[1, 2]
    gains: str = Field(description="Merged mechanism of gain, or empty.")
    pays: str = Field(description="Merged mechanism of loss, or empty.")
    sources: list[str] = Field(description="Ids of the claims that named this player.")
    matters: Score = Field(description="How much this player's fate changes the subject's outcome.")
    hurts: bool = Field(description="True if the subject would rather not hear it.")
    verdict: Literal["lock", "cut"]
    cut_reason: Literal["none", "fluff", "generic", "duplicate", "irrelevant"]


class StakeReview(BaseModel):
    players: list[Player]
    sharpest_pain: str = Field(description="The uncomfortable truth the subject most needs to hear, or empty.")
