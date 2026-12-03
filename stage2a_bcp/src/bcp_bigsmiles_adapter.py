"""Explicit, lossy projection of verified diblock BigSMILES into repeat units.

Connector syntax is retained as metadata; projected repeat-unit SMILES are not
chemically equivalent to the original BigSMILES polymer graph.
"""
import hashlib
import json
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.error")

BLOCK = re.compile(r"\{([^{}]*)\}")
CONNECTOR = re.compile(r"\[(?:\$|<|>)?\]")


def parse_diblock(bigsmiles):
    text = str(bigsmiles).strip()
    matches = list(BLOCK.finditer(text))
    if len(matches) != 2 or text.count("{") != 2 or text.count("}") != 2:
        raise ValueError("expected exactly two non-nested BigSMILES blocks")
    blocks = []
    for match in matches:
        raw = match.group(1)
        units = []
        for part in raw.split(","):
            unit = CONNECTOR.sub("", part)
            mol = Chem.MolFromSmiles(unit)
            if not unit or mol is None:
                raise ValueError(f"unparseable projected repeat unit: {unit[:80]}")
            units.append({"smiles": unit, "canonical": Chem.MolToSmiles(mol)})
        if len(units) > 4:
            raise ValueError("more than four repeat-unit alternatives in one block")
        blocks.append({"raw": raw, "units": units,
                       "connectors": CONNECTOR.findall(raw)})
    # The split groups reversed A/B systems together; model inputs keep A/B order.
    chemistry = sorted(tuple(sorted(unit["canonical"] for unit in block["units"])) for block in blocks)
    group = hashlib.sha256(json.dumps(chemistry).encode()).hexdigest()[:20]
    return {"raw": text, "blocks": blocks, "chemistry_group": group,
            "outside_blocks": [text[:matches[0].start()],
                               text[matches[0].end():matches[1].start()],
                               text[matches[1].end():]]}
