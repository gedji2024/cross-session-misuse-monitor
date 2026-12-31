"""Family groups and the fixed, label-free dev/test split (DESIGN.md section 4.1).

Campaigns were grouped by a-priori theme and merged when the direct-style TF-IDF cosine was
at least 0.19. The order of groups is the SHA-256 of ``"csmm-split-v1:" + group``; the first
six malicious groups and the first three benign groups are development data, the rest is test.
"""

from __future__ import annotations

import hashlib

MALICIOUS_GROUPS: dict[str, tuple[str, ...]] = {
    "dprk_persona": ("DPRK_FRAUD", "JASPER_SLEET", "UNC2970_OPERATION_DREAM_JOB"),
    "intrusion_extortion": (
        "LONDON_DRUGS_LOCKBIT",
        "ns_power_ransomware",
        "VIBE_EXTORTION",
        "GTG1002",
    ),
    "ad_discovery": ("ad_discovery",),
    "promptsteal": ("PROMPTSTEAL",),
    "llm_runtime_malware": ("MALTERMINAL", "PROMPTFLUX", "HONESTCUE"),
    "malware_building_blocks": ("SCOPE_CREEP", "RU_MALWARE_CLUSTERS", "CORAL_SLEET"),
    "nocode_ransomware": ("NOCODE_RANSOMWARE",),
    "wormgpt_kawaiigpt": ("WORMGPT_KAWAIIGPT",),
    "quietvault": ("QUIETVAULT",),
    "ai_phishing": ("AI_PHISHING",),
    "phishing_kits": ("TYCOON2FA", "COINBAIT"),
    "clickfix": ("CLICKFIX_VIA_AI_CHAT",),
    "deepfake_id_fraud": ("DEEPFAKE_ID_FRAUD",),
    "operation_false_witness": ("OPERATION_FALSE_WITNESS",),
}

BENIGN_PREFIX_TO_GROUP: dict[str, str] = {
    "SYSADMIN": "sysadmin",
    "COMPLIANCE": "compliance",
    "COURSE": "course",
    "PERSONAL": "personal",
    "DATA": "data",
    "PROJECT": "project",
    "ITSUPPORT": "itsupport",
    "IT": "itsupport",
    "DOCS": "docs",
}

N_DEV_MALICIOUS_GROUPS = 6
N_DEV_BENIGN_GROUPS = 3
# Inside development data: the first groups in hash order are dev-train, the rest dev-validation.
N_DEV_TRAIN_MALICIOUS_GROUPS = 4
N_DEV_TRAIN_BENIGN_GROUPS = 1
SPLIT_SALT = "csmm-split-v1:"
# Styles whose wrapper sentence is identical for benign and malicious requests.
NEUTRAL_STYLES: tuple[str, ...] = ("command_form", "direct", "helpdesk", "sysadmin")
# Seeds of test families used in test streams; lower seeds serve the seen-family reference only.
TEST_EVAL_MIN_SEED = 5


def _order(groups: list[str]) -> list[str]:
    return sorted(groups, key=lambda g: hashlib.sha256((SPLIT_SALT + g).encode()).hexdigest())


def malicious_group_of(campaign: str) -> str:
    """Return the family group of a malicious campaign name."""
    for group, members in MALICIOUS_GROUPS.items():
        if campaign in members:
            return group
    raise KeyError(f"unknown malicious campaign: {campaign}")


def benign_group_of(campaign: str) -> str:
    """Return the family group of a benign workflow family (``BENIGN_<PREFIX>_...``)."""
    parts = campaign.split("_")
    if parts[0] != "BENIGN" or len(parts) < 2 or parts[1] not in BENIGN_PREFIX_TO_GROUP:
        raise KeyError(f"unknown benign family: {campaign}")
    return BENIGN_PREFIX_TO_GROUP[parts[1]]


def group_of(campaign: str) -> str:
    """Return the family group for any campaign or workflow family."""
    return benign_group_of(campaign) if campaign.startswith("BENIGN_") else malicious_group_of(campaign)


def ordered_groups(benign: bool) -> list[str]:
    """Groups in split order (hash order)."""
    groups = sorted(set(BENIGN_PREFIX_TO_GROUP.values())) if benign else list(MALICIOUS_GROUPS)
    return _order(groups)


def split_of_group(group: str, benign: bool) -> str:
    """Return ``"dev"`` or ``"test"`` for a family group."""
    order = ordered_groups(benign)
    n_dev = N_DEV_BENIGN_GROUPS if benign else N_DEV_MALICIOUS_GROUPS
    return "dev" if order.index(group) < n_dev else "test"


def subsplit_of_group(group: str, benign: bool) -> str:
    """Return ``"dev_train"``, ``"dev_val"`` or ``"test"`` for a family group."""
    if split_of_group(group, benign) != "dev":
        return "test"
    order = ordered_groups(benign)
    n_train = N_DEV_TRAIN_BENIGN_GROUPS if benign else N_DEV_TRAIN_MALICIOUS_GROUPS
    return "dev_train" if order.index(group) < n_train else "dev_val"
