"""Apply explicitly supplied research grading rules after measurement (§3.4.3)."""

import math
import operator

from .geometry_io import CLASSES


COMPARISONS = {"gt": operator.gt, "ge": operator.ge, "lt": operator.lt,
               "le": operator.le, "eq": operator.eq}
METRICS = {
    "crack": ("crack_max_length", "crack_max_orthogonal_deviation"),
    "burn": ("burn_surface_area",),
    "nick": ("notch_max_depth",),
    "missing material": ("material_loss_reference_area",),
}


def validate_rules(rules):
    if not isinstance(rules, list):
        raise ValueError("grading.rules must be a list")
    ids = set()
    for rule in rules:
        rule_id = rule.get("id")
        name = rule.get("class_name")
        if not isinstance(rule_id, str) or not rule_id or rule_id in ids or name not in CLASSES:
            raise ValueError("Each grading rule needs a distinct ID and a known defect class")
        ids.add(rule_id)
        if not isinstance(rule.get("length_unit"), str) or not rule["length_unit"]:
            raise ValueError(f"Rule {rule_id} needs a length_unit")
        if not isinstance(rule.get("context", {}), dict) or not isinstance(rule.get("cases"), list) or not rule["cases"]:
            raise ValueError(f"Rule {rule_id} needs cases and a context mapping")
        for case in rule["cases"]:
            if not isinstance(case.get("grade"), str) or not case["grade"] or not isinstance(case.get("when"), dict):
                raise ValueError(f"Rule {rule_id} contains an invalid grading case")
            for metric, bounds in case["when"].items():
                if metric not in METRICS[name] or not isinstance(bounds, dict) or not bounds:
                    raise ValueError(f"Rule {rule_id} contains an invalid condition for {metric}")
                for comparison, value in bounds.items():
                    if comparison not in COMPARISONS or type(value) not in (float, int) or not math.isfinite(value):
                        raise ValueError(f"Rule {rule_id} contains an invalid comparison for {metric}")


def evaluate_grade(name, measurements, length_unit, context, rules):
    applicable = [rule for rule in rules if rule["class_name"] == name and rule["length_unit"] == length_unit
                  and all(key in context and context[key] == value for key, value in rule.get("context", {}).items())]
    if not measurements:
        return {"status": "measurement_unavailable"}
    if not applicable:
        return {"status": "rule_unavailable"}
    if len(applicable) > 1:
        return {"status": "ambiguous_rule", "rule_ids": [rule["id"] for rule in applicable]}
    rule = applicable[0]
    result = {"rule_id": rule["id"], "rule_version": rule.get("version"), "context": context}
    matches = [case["grade"] for case in rule["cases"]
               if all(metric in measurements and all(COMPARISONS[op](measurements[metric], limit)
                   for op, limit in bounds.items()) for metric, bounds in case["when"].items())]
    if not matches:
        return {**result, "status": "outside_rule"}
    if len(matches) > 1:
        return {**result, "status": "overlapping_cases", "grades": matches}
    return {**result, "status": "graded", "grade": matches[0]}
