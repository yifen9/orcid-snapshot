import argparse
import json
import os
import re
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard

BATCH_ROWS = 1 << 16
CHUNK_ROWS = 1 << 21
WRITE_ROWS = 1 << 18
PRELOAD_ROWS = 1 << 20
LOOKUP_ROWS = 1 << 18
U64 = np.uint64
TS_TEMPLATE = np.frombuffer(b"0000-00-00T00:00:00.000Z", dtype=np.uint8)
TS_FORM = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.(\d{3})Z")
PLAIN_SUFFIX = (
    " (null when a column named in it is null; numbers written in plain decimal)"
)
NAME_LIST = re.compile(r", and |, | and ")


def splitmix64(values):
    with np.errstate(over="ignore"):
        z = np.asarray(values, dtype=U64) + U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
        return z ^ (z >> U64(31))


def orcid_code(text):
    digits = text.replace("-", "")
    return int(digits[:15]) * 16 + (10 if digits[15] == "X" else int(digits[15]))


def must(pattern, text):
    found = re.fullmatch(pattern, text)
    if found is None:
        raise ValueError("unrecognised text: " + text)
    return found


def find(pattern, text):
    found = re.search(pattern, text)
    if found is None:
        raise ValueError("unrecognised text: " + text)
    return found


def names_of(text):
    return [name for name in NAME_LIST.split(text.strip()) if name]


def plain(name):
    bad = not isinstance(name, str) or name in ("", ".", "..")
    if bad or any(char in name for char in "/\\\0"):
        raise ValueError("not a plain name: " + repr(name))
    return name


def file_names(value):
    if isinstance(value, list):
        return [name for item in value for name in file_names(item)]
    if not isinstance(value, dict):
        return []
    names = [name for item in value.values() for name in file_names(item)]
    if "file" in value and not isinstance(value["file"], dict):
        names.append(value["file"])
    return names


def numpy_of(array, fill):
    return pc.fill_null(array, fill).to_numpy(zero_copy_only=False)


def valid_of(array):
    return array.is_valid().to_numpy(zero_copy_only=False)


def null_where(array, mask):
    if not mask.any():
        return array
    return pc.if_else(pa.array(mask), pa.scalar(None, array.type), array)


def as_text(array):
    if pa.types.is_string(array.type):
        return array
    return pc.cast(array, pa.string())


def decimal_digits(values, width):
    out = np.empty((len(values), width), dtype=np.uint8)
    rest = np.asarray(values, dtype=np.int64).copy()
    for position in range(width - 1, -1, -1):
        out[:, position] = rest % 10 + 48
        rest //= 10
    return out


def fixed_strings(chars, valid):
    rows, width = chars.shape
    offsets = np.arange(0, (rows + 1) * width, width, dtype=np.int32)
    data = np.ascontiguousarray(chars)
    array = pa.Array.from_buffers(
        pa.string(), rows, [None, pa.py_buffer(offsets), pa.py_buffer(data)]
    )
    return null_where(array, ~valid)


def orcid_strings(codes, valid):
    codes = np.asarray(codes, dtype=U64)
    digits = decimal_digits((codes >> U64(4)).astype(np.int64), 15)
    check = (codes & U64(15)).astype(np.uint8)
    chars = np.full((len(codes), 19), 45, dtype=np.uint8)
    for start, low, high in ((0, 0, 4), (5, 4, 8), (10, 8, 12), (15, 12, 15)):
        chars[:, start : start + high - low] = digits[:, low:high]
    chars[:, 18] = np.where(check == 10, 88, 48 + check)
    return fixed_strings(chars, valid)


def civil_from_days(days):
    z = days + 719468
    era = np.where(z >= 0, z, z - 146096) // 146097
    day_of_era = z - era * 146097
    year_of_era = (
        day_of_era - day_of_era // 1460 + day_of_era // 36524 - day_of_era // 146096
    ) // 365
    day_of_year = day_of_era - (
        365 * year_of_era + year_of_era // 4 - year_of_era // 100
    )
    shifted = (5 * day_of_year + 2) // 153
    day = day_of_year - (153 * shifted + 2) // 5 + 1
    month = np.where(shifted < 10, shifted + 3, shifted - 9)
    return year_of_era + era * 400 + (month <= 2), month, day


def timestamp_strings(ms, valid):
    ms = np.where(valid, ms, 0).astype(np.int64)
    days = ms // 86400000
    rest = ms - days * 86400000
    year, month, day = civil_from_days(days)
    chars = np.tile(TS_TEMPLATE, (len(ms), 1))
    parts = (
        (0, 4, year),
        (5, 2, month),
        (8, 2, day),
        (11, 2, rest // 3600000),
        (14, 2, rest // 60000 % 60),
        (17, 2, rest // 1000 % 60),
        (20, 3, rest % 1000),
    )
    for start, width, part in parts:
        chars[:, start : start + width] = decimal_digits(part, width)
    return fixed_strings(chars, valid)


def days_from_civil(year, month, day):
    year -= month <= 2
    era = year // 400
    year_of_era = year - era * 400
    day_of_year = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    day_of_era = year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year
    return era * 146097 + day_of_era - 719468


def literal_ms(text):
    match = TS_FORM.fullmatch(text or "")
    if match is None:
        return 0
    year, month, day, hour, minute, second, milli = (int(g) for g in match.groups())
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour < 24):
        return 0
    if minute >= 60 or second >= 60:
        return 0
    value = days_from_civil(year, month, day) * 86400000
    value += hour * 3600000 + minute * 60000 + second * 1000 + milli
    again = timestamp_strings(np.array([value]), np.array([True]))[0].as_py()
    return value if again == text else 0


def list_parts(lists):
    offsets = lists.offsets.to_numpy().astype(np.int64)
    start = int(offsets[0])
    flat = lists.values.slice(start, int(offsets[-1]) - start)
    return offsets - start, flat, valid_of(lists)


def make_list(offsets, values, valid):
    item = pa.list_(pa.field("item", values.type, nullable=False))
    return pa.ListArray.from_arrays(
        pa.array(offsets, pa.int32()), values, type=item, mask=pa.array(~valid)
    )


def concat(parts, rows):
    arrays = []
    for part in parts:
        arrays.append(pa.scalar(part) if isinstance(part, str) else as_text(part))
    if all(isinstance(array, pa.Scalar) for array in arrays):
        return pa.repeat(pa.scalar("".join(parts)), rows)
    return pc.binary_join_element_wise(*arrays, "")


class Step:
    def __init__(self, out, reads, needs, run, kind="", field=None):
        self.out = out
        self.reads = list(reads)
        self.needs = list(needs)
        self.run = run
        self.kind = kind
        self.field = field


class Env:
    def __init__(self, raw, resolved, rows, shared=None):
        self.raw = raw
        self.resolved = resolved
        self.rows = rows
        self.shared = shared
        self.out = {}
        self.ms = {}

    def get(self, name):
        return self.out[name] if name in self.out else self.raw[name]


class Lookup:
    def __init__(self, index, path, columns, listed):
        self.index = index
        self.path = path
        self.columns = columns
        self.listed = listed


class Plan:
    def __init__(self, steps, outputs, lookups=(), finish=None, extra=(), code=None):
        self.steps = steps
        self.outputs = outputs
        self.lookups = list(lookups)
        self.finish = finish
        self.extra = list(extra)
        orcids = (step.reads[0] for step in steps if step.kind == "orcid")
        self.code = code if code is not None else next(orcids, None)

    def reads(self):
        names = []
        sources = [step.reads for step in self.steps]
        sources += [[lookup.index] for lookup in self.lookups] + [self.extra]
        for group in sources:
            for name in group:
                if name not in names:
                    names.append(name)
        return names

    def project(self, outputs, passthrough=()):
        wanted = set(outputs)
        chosen = []
        for step in reversed(self.steps):
            if step.out in wanted:
                chosen.append(step)
                wanted.update(step.needs)
        chosen.reverse()
        for name in passthrough:
            chosen.append(passthrough_step(name, name))
        reads = {name for step in chosen for name in step.reads}
        lookups = [lookup for lookup in self.lookups if lookup.index in reads]
        return Plan(chosen, list(outputs) + list(passthrough), lookups, code=self.code)

    def run(self, env):
        for step in self.steps:
            env.out[step.out] = step.run(env)
        if self.finish is not None:
            return self.finish(env)
        arrays = [env.out[name] for name in self.outputs]
        return pa.RecordBatch.from_arrays(arrays, names=self.outputs)


def passthrough_step(out, column):
    return Step(out, [column], [], lambda env: env.raw[column])


def copy_step(column):
    return passthrough_step(column, column)


def orcid_step(out, column):
    def run(env):
        codes = env.raw[column]
        return orcid_strings(numpy_of(codes, 0), valid_of(codes))

    return Step(out, [column], [], run, "orcid")


def timestamp_value(env, literal, ms, valid):
    text = env.raw[literal]
    given = valid_of(text)
    value = pc.coalesce(text, timestamp_strings(ms, valid))
    base = np.where(given, 0, np.where(valid, ms, 0)).astype(np.int64)
    if given.any():
        chosen = text.filter(pa.array(given)).to_pylist()
        base[given] = [literal_ms(item) for item in chosen]
    return value, base


def base_ms(env, name):
    if name not in env.ms:
        env.ms[name] = np.array([literal_ms(t) for t in env.get(name).to_pylist()])
    return env.ms[name]


def timestamp_step(out, literal, stored):
    def run(env):
        column = env.raw[stored]
        ms = numpy_of(pc.cast(column, pa.int64()), 0)
        value, env.ms[out] = timestamp_value(env, literal, ms, valid_of(column))
        return value

    return Step(out, [literal, stored], [], run)


def timestamp_delta_step(out, literal, delta, base):
    def run(env):
        column = env.raw[delta]
        ms = numpy_of(column, 0).astype(np.int64) + base_ms(env, base)
        value, env.ms[out] = timestamp_value(env, literal, ms, valid_of(column))
        return value

    return Step(out, [literal, delta], [base], run)


def orcid_reference_step(out, literal, column, own):
    def run(env):
        codes = env.raw[column]
        given = valid_of(codes)
        code = numpy_of(codes, 0).astype(U64)
        other = orcid_strings(code, given & (code != 0))
        value = pc.if_else(pa.array(given & (code == 0)), env.out[own], other)
        return pc.coalesce(env.raw[literal], value)

    return Step(out, [literal, column], [own], run)


def element_field_step(out, literal, position, field, lists_name):
    def run(env):
        lists = env.out[lists_name]
        offsets, flat, valid = list_parts(lists)
        place = env.raw[position]
        k = numpy_of(place, 0).astype(np.int64)
        ok = valid_of(place) & valid & (k >= 1) & (k <= np.diff(offsets))
        if ok.any():
            index = np.where(ok, offsets[:-1] + k - 1, 0)
            picked = null_where(flat.field(field).take(pa.array(index)), ~ok)
        else:
            picked = pa.nulls(env.rows, pa.string())
        return pc.coalesce(env.raw[literal], picked)

    return Step(out, [literal, position], [lists_name], run)


def substitute_step(out, literal, template, char, by):
    def run(env):
        parts = pc.split_pattern(env.raw[template], char)
        return pc.coalesce(env.raw[literal], pc.binary_join(parts, env.out[by]))

    return Step(out, [literal, template], [by], run)


def expression(text, known):
    raw = re.fullmatch(
        r"(\w+) written in decimal, left-padded with '0' to at least (\d+) digits "
        r"\(null when \1 is null\)",
        text,
    )
    if raw:
        name, width = raw.group(1), int(raw.group(2))

        def padded(env):
            return pc.utf8_lpad(as_text(env.get(name)), width=width, padding="0")

        return padded, [name]
    text = text.removesuffix(PLAIN_SUFFIX)
    either = re.fullmatch(r"coalesce\((\w+), (\w+)\)", text)
    if either:
        first, second = either.groups()

        def coalesced(env):
            return pc.coalesce(as_text(env.get(first)), as_text(env.get(second)))

        return coalesced, [first, second]
    parts = []
    for token in text.split(" || "):
        if re.fullmatch(r"'[^']*'", token):
            parts.append((True, token[1:-1]))
        elif re.fullmatch(r"\w+", token):
            parts.append((False, token))
        else:
            raise ValueError("unrecognised expression: " + text)

    def joined(env):
        values = [value if fixed else env.get(value) for fixed, value in parts]
        return concat(values, env.rows)

    return joined, [value for fixed, value in parts if not fixed]


def derived_step(rule, known):
    form = re.fullmatch(
        r"(\w+) = null when bit (\d+) of (\w+) is set; else (\w+) when \4 is non-null; "
        r"else(?:, when (\w+) is non-null,)? (.+?)(?:; else null)?",
        rule,
    )
    if form is None:
        return member_max_step(rule)
    out, bit, flags, literal, condition, text = form.groups()
    bit = int(bit)
    evaluate, names = expression(text, known)

    def run(env):
        value = evaluate(env)
        if condition is not None:
            value = null_where(value, ~valid_of(env.out[condition]))
        value = pc.coalesce(env.raw[literal], value)
        mask = numpy_of(env.raw[flags], 0).astype(np.int64) >> bit & 1
        return null_where(value, mask.astype(bool))

    needs = [name for name in names + [condition] if name in known]
    reads = [literal, flags] + [name for name in names if name not in known]
    return Step(out, reads, needs, run)


def member_max_step(rule):
    form = re.fullmatch(
        r"(\w+) = null when bit (\d+) of (\w+) is set, else (\w+) when non-null, else "
        r"the greatest \(string order\) non-null (\w+) among the (\w+)'s members, "
        r"null when there is none",
        rule,
    )
    if form is None:
        raise ValueError("unrecognised derived rule: " + rule)
    out, bit, flags, literal = form.group(1), int(form.group(2)), *form.group(3, 4)

    def run(env):
        value = pc.coalesce(env.raw[literal], env.raw["__max"])
        mask = numpy_of(env.raw[flags], 0).astype(np.int64) >> bit & 1
        return null_where(value, mask.astype(bool))

    return Step(out, [literal, flags, "__max"], [], run, "max", form.group(5))


def member_reference_step(out, names, field, elements):
    member_name, part_name, literal_name = names

    def run(env):
        offsets, flat, valid = list_parts(env.raw[out])
        count = len(flat)
        parents = np.repeat(np.arange(env.rows), np.diff(offsets))
        member = numpy_of(flat.field(member_name), 0).astype(np.int64)
        part = numpy_of(flat.field(part_name), 0).astype(np.int64)
        literal = flat.field(literal_name).cast(elements.type)
        given = valid_of(literal)
        member_offsets, member_flat, member_order = env.shared
        start = numpy_of(env.raw["__start"], 0).astype(np.int64)
        need = ~given
        row = member_order[start[parents[need]] + member[need]]
        position = np.zeros(count, dtype=np.int64)
        position[need] = member_offsets[row] + part[need] - 1
        if len(member_flat):
            picked = member_flat.take(pa.array(position))
        else:
            picked = literal
        both = pa.concat_arrays([picked, literal])
        index = np.where(given, count + np.arange(count), np.arange(count))
        return make_list(offsets, both.take(pa.array(index)), valid)

    return Step(out, [out, "__start"], [], run, "lists", field)


def code_points(text):
    return "".join(chr(int(code, 16)) for code in re.findall(r"U\+([0-9A-F]+)", text))


MODIFIERS = (
    (r"(?:with )?A-Z mapped to a-z", lambda found: pc.ascii_lower),
    (
        r"without its leading '([^']*)'",
        lambda found: lambda v: pc.utf8_slice_codeunits(v, len(found.group(1))),
    ),
    (
        r"with every '([^']*)' removed",
        lambda found: lambda v: pc.replace_substring(v, found.group(1), ""),
    ),
    (
        r"stripped of leading and trailing ((?:U\+[0-9A-F]+(?:, )?)+)",
        lambda found: lambda v: pc.utf8_trim(v, code_points(found.group(1))),
    ),
)


def modifier(text):
    for pattern, make in MODIFIERS:
        found = re.fullmatch(pattern, text)
        if found:
            return make(found)
    raise ValueError("unrecognised change: " + text)


def term(text):
    found = must(r"'([^']*)'|(\w+)\[(\d+):(\d+)\]|(\w+)", text)
    literal, sliced, low, high, name = found.groups()
    if sliced:
        return lambda get: pc.utf8_slice_codeunits(get(sliced), int(low), int(high))
    if name:
        return lambda get: get(name)
    return lambda get: pa.scalar(literal)


def joined_terms(text):
    parts = [term(token) for token in text.split(" + ")]
    if len(parts) == 1:
        return parts[0]
    return lambda get: pc.binary_join_element_wise(*[p(get) for p in parts], "")


def transform(text):
    head, then, tail = text.rpartition(", then ")
    if then:
        inner, change = transform(head), modifier(tail)
        return lambda get: change(inner(get))
    text = text.removesuffix(" (code points)")
    for pattern, _ in MODIFIERS:
        found = re.fullmatch(r"(?P<subject>.+?) (?P<change>" + pattern + ")", text)
        if found:
            inner, change = transform(found["subject"]), modifier(found["change"])
            return lambda get: change(inner(get))
    return joined_terms(text)


def code_rules(text):
    rules = {}
    for clause in text.split(": ", 1)[1].split("; "):
        found = re.fullmatch(r"(\d+) (.+)", clause)
        if found:
            rule = found.group(2)
            rules[int(found.group(1))] = None if rule == "null" else transform(rule)
    return rules


def coded_value(rules, get, code, rows):
    result = pa.nulls(rows, pa.string())
    kind = numpy_of(get(code), 0).astype(np.int64)
    if not np.isin(kind, list(rules)).all():
        raise ValueError("unknown code in " + code)
    for value, rule in rules.items():
        mask = kind == value
        if rule is None or not mask.any():
            continue
        chosen = pa.array(mask)
        replacement = rule(lambda name, chosen=chosen: get(name).filter(chosen))
        result = pc.replace_with_mask(result, chosen, replacement.cast(pa.string()))
    return result


def fallback_value(text):
    found = re.fullmatch(r"true if (\w+) is non-null else null", text)
    if found:
        name = found.group(1)
        return lambda get, rows: pc.if_else(
            get(name).is_valid(), True, pa.scalar(None, pa.bool_())
        )
    found = must(r"(.+) when (.+) are non-null, else null", text)
    build, names = joined_terms(found.group(1)), names_of(found.group(2))

    def value(get, rows):
        missing = np.zeros(rows, dtype=bool)
        for name in names:
            missing |= ~valid_of(get(name))
        return null_where(pc.cast(build(get), pa.string()), missing)

    return value


class Elements:
    def __init__(self, package):
        spec = package.extraction["external_id_element"]
        self.stored = names_of(spec["fields"])
        self.defaults = {}
        self.outputs = []
        self.package = package
        for clause in spec["decode"].split("; "):
            self.parse(clause)
        self.type = self.decode(pa.array([], self.stored_type())).type

    def stored_type(self):
        extraction = self.package.extraction
        specs = [spec["file"] for spec in extraction["dictionaries"].values()]
        specs += [spec["files"][0] for spec in extraction["tables"].values()]
        for item in specs:
            for field in pq.read_schema(self.package.full_path(item["file"])):
                kind = field.type
                nested = pa.types.is_list(kind) and pa.types.is_struct(kind.value_type)
                if nested and [f.name for f in kind.value_type] == self.stored:
                    return kind.value_type
        raise ValueError("no stored column holds external-id elements")

    def parse(self, clause):
        found = re.fullmatch(r"(\w+) null means (\d+)", clause)
        if found:
            self.defaults[found.group(1)] = int(found.group(2))
            return
        found = re.fullmatch(r"(\w+) = (\w+) rule", clause)
        if found:
            code = found.group(2)
            rules = code_rules(self.package.extraction["functions"][code])
            self.outputs.append(
                (found.group(1), lambda get, rows: coded_value(rules, get, code, rows))
            )
            return
        found = re.fullmatch(r"(\w+) = (\w+)", clause)
        if found:
            name = found.group(2)
            self.outputs.append((found.group(1), lambda get, rows: get(name)))
            return
        found = re.fullmatch(
            r"(\w+) = null if (\w+) & (\d+) else (\w+) if non-null else \((.+)\)",
            clause,
        )
        if found:
            out, flags, bit, literal, rest = found.groups()
            fallback = fallback_value(rest)

            def flagged(get, rows):
                value = pc.coalesce(get(literal), fallback(get, rows))
                mask = numpy_of(get(flags), 0).astype(np.int64) & int(bit)
                return null_where(value, mask > 0)

            self.outputs.append((out, flagged))
            return
        self.outputs.append(self.template_output(clause))

    def template_output(self, clause):
        found = must(
            r"(\w+) = null if (\w+) = (\d+), (\w+) if \2 = (\d+), else (.+?) of (\w+) row "
            r"(\w+) = \2, where (\w+) is (.+?)(?: \(.*\))?",
            clause,
        )
        out, index, empty, literal, own, terms, source, key, part, choices = (
            found.groups()
        )
        spec = self.package.extraction["dictionaries"][source]
        table = pq.read_table(self.package.full_path(spec["file"]["file"]))
        keys = numpy_of(table.column(key), 0).astype(np.int64)
        size = int(keys.max(initial=0)) + 1
        names = [name for name in table.column_names if name != key]
        place = np.full(size, -1, dtype=np.int64)
        place[keys] = np.arange(len(keys))
        taken = pa.array(np.maximum(place, 0), mask=place < 0)
        columns = {name: table.column(name).take(taken) for name in names}
        columns = {name: column.combine_chunks() for name, column in columns.items()}
        options = [
            must(r"(\w+) for (\w+) '([^']*)'", option).groups()
            for option in choices.split(" and ")
        ]
        tokens = terms.split(" + ")

        def value(get, rows):
            code = numpy_of(get(index), 0).astype(np.int64)
            inside = (code >= 0) & (code < size)
            taken = pa.array(np.where(inside, code, 0), mask=~inside)
            looked = {name: columns[name].take(taken) for name in names}
            chosen = pa.nulls(rows, pa.string())
            for name, column, wanted in options:
                match = pc.fill_null(pc.equal(looked[column], wanted), False)
                chosen = pc.if_else(match, get(name), chosen)
            parts = [chosen if token == part else looked[token] for token in tokens]
            url = pc.binary_join_element_wise(*parts, "")
            url = pc.if_else(pa.array(code == int(own)), get(literal), url)
            return null_where(url, code == int(empty))

        return out, value

    def decode(self, flat):
        rows = len(flat)
        values = {}
        for name in flat.type.names:
            column = flat.field(name)
            if name in self.defaults:
                column = pc.fill_null(column, self.defaults[name])
            values[name] = column

        def get(name):
            return values[name]

        names = []
        for out, build in self.outputs:
            values[out] = build(get, rows)
            names.append(out)
        return pa.StructArray.from_arrays([values[n] for n in names], names=names)

    def decode_lists(self, lists):
        offsets, flat, valid = list_parts(lists)
        return make_list(offsets, self.decode(flat), valid)


def elements_step(out, column, elements):
    def run(env):
        return elements.decode_lists(env.raw[column])

    return Step(out, [column], [], run)


def resolved_step(out, index, column, decode=None):
    def run(env):
        value = env.resolved[(index, column)]
        return value if decode is None else decode(value)

    return Step(out, [index], [], run)


def shard_row_groups(path, rows_per_shard):
    metadata = pq.ParquetFile(path).metadata
    sizes = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
    groups, position = [], 0
    for wanted in rows_per_shard:
        taken, total = [], 0
        while total < wanted:
            taken.append(position)
            total += sizes[position]
            position += 1
        if total != wanted:
            raise ValueError(f"row groups of {path} do not follow rows_per_shard")
        groups.append(taken)
    return groups


def read_batches(path, groups, columns, rows=BATCH_ROWS):
    if groups is not None and not groups:
        return
    handle = pq.ParquetFile(path, pre_buffer=False, buffer_size=1 << 22)
    yield from handle.iter_batches(
        batch_size=rows, row_groups=groups, columns=columns, use_threads=False
    )


class Cursor:
    def __init__(self, paths, columns, code):
        self.streams = [read_batches(path, None, columns) for path in paths]
        self.pending = [None] * len(paths)
        self.code = code

    def below(self, bound, wanted):
        parts = []
        for position, stream in enumerate(self.streams):
            while True:
                batch = self.pending[position]
                self.pending[position] = None
                if batch is None:
                    batch = next(stream, None)
                if batch is None:
                    break
                codes = numpy_of(batch.column(self.code), 0)
                cut = len(codes)
                if bound is not None:
                    cut = int(np.searchsorted(codes, U64(bound), "left"))
                keep = np.isin(codes[:cut], wanted)
                if keep.any():
                    parts.append(batch.slice(0, cut).filter(pa.array(keep)))
                if cut < len(codes):
                    self.pending[position] = batch.slice(cut)
                    break
        return pa.Table.from_batches(parts) if parts else None


class Rechunk:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.pending = []
        self.count = 0

    def take(self, rows):
        while self.count < rows:
            batch = next(self.batches, None)
            if batch is None:
                raise ValueError("value rows end before their forms")
            self.pending.append(batch)
            self.count += batch.num_rows
        table = pa.Table.from_batches(self.pending)
        rest = table.slice(rows)
        self.pending = rest.to_batches()
        self.count = rest.num_rows
        return table.slice(0, rows)


def person_chunks(tables, code, rows):
    pending, count = [], 0
    for table in tables:
        pending.append(table)
        count += table.num_rows
        if count < rows:
            continue
        whole = pa.concat_tables(pending)
        codes = numpy_of(whole.column(code), 0)
        cut = int(np.searchsorted(codes, codes[-1], "left"))
        if cut == 0:
            continue
        yield whole.slice(0, cut), int(codes[-1])
        pending, count = [whole.slice(cut)], whole.num_rows - cut
    if pending:
        yield pa.concat_tables(pending), None


def collect(batches):
    batches = list(batches)
    return pa.Table.from_batches(batches) if batches else None


def parse_layout(entry):
    text = entry.get("keys", "")
    if re.fullmatch(r"(?:the 0-based )?row index is the code.*", text):
        return {"kind": "dictionary"}
    if text == "as in the source" or text.startswith("sorted by "):
        return {"kind": "stored"}
    if re.search(r"\bstored\b", text):
        return {"kind": "stored"}
    form = re.fullmatch(
        r"no key columns: within the same shard order, (?:mention i of (\w+)|\w+ "
        r"mention i) owns the next (\w+)\[i\] rows; (.+) repeat (?:the|that \w+) "
        r"mention's",
        text,
    )
    if form:
        keys = names_of(form.group(3))
        return {
            "kind": "owns",
            "parent": form.group(1),
            "count": form.group(2),
            "keys": keys,
        }
    form = re.fullmatch(
        r"no key columns: in each shard, (\w+) row i owns the next (\w+)\[i\] rows and "
        r"gives their (.+)",
        text,
    )
    if form:
        keys = names_of(form.group(3))
        return {
            "kind": "owns",
            "parent": form.group(1),
            "count": form.group(2),
            "keys": keys,
        }
    form = re.fullmatch(
        r"no key columns: the rows are the (\w+) rows with (\w+) true, in the same order; "
        r"(.+) are those of that \1 row",
        text,
    )
    if form:
        return {
            "kind": "subset",
            "parent": form.group(1),
            "column": form.group(2),
            "value": None,
            "keys": names_of(form.group(3)),
            "lists": [],
        }
    form = re.fullmatch(
        r"no key columns: in each shard, row i is the i-th (\w+) row of that shard with "
        r"(\w+) ([\w-]+)(?: \(code \d+\))?; (.+)",
        text,
    )
    if form:
        clauses = form.group(4).split("; ")
        pairs = re.findall(r"(\w+) = [^,]*?that row's (\w+)", clauses[0])
        if any(out != source for out, source in pairs):
            raise ValueError("renamed key columns: " + text)
        return {
            "kind": "subset",
            "parent": form.group(1),
            "column": form.group(2),
            "value": form.group(3),
            "keys": [out for out, source in pairs],
            "lists": parse_lists(clauses[1:]),
        }
    form = re.fullmatch(
        r"no key columns: in each shard the rows split into segments, one per (\w+) row "
        r"in order, each ending at its row with (\w+) null",
        text,
    )
    if form:
        return {"kind": "segments", "parent": form.group(1), "marker": form.group(2)}
    form = re.fullmatch(
        r"no key columns: within a shard the (\w+) rows of each \w+(?:, and within it of "
        r"each \w+,)? are contiguous, and row i belongs to the i-th run of equal "
        r"\(?([\w, ]+?)\)? in row order",
        text,
    )
    if form:
        columns = names_of(form.group(2))
        return {"kind": "runs", "parent": form.group(1), "columns": columns}
    form = re.fullmatch(
        r"one row per cell \((\w+), (\w+)\); in each shard the cells follow (\w+) rows in "
        r"order, each \1 having one cell per \2 of conventions\.(\w+)\[(\w+)\] in that "
        r"order; a cell expands to (\d+) source rows (\w+) 0\.\.\d+ with (\w+) = (\w+) is "
        r"not null, (\w+) = the (\w+), (\w+) = one-hot\(\9\) when \8, else \10",
        text,
    )
    if form:
        return {
            "kind": "cells",
            "parent": form.group(3),
            "measure": form.group(2),
            "map": form.group(4),
            "section": form.group(5),
            "bins": int(form.group(6)),
            "bin": form.group(7),
            "measured": form.group(8),
            "measured_bin": form.group(9),
            "p_internal": form.group(10),
            "vector": form.group(11),
            "p": form.group(12),
        }
    form = re.fullmatch(
        r"one row per form; the form's source rows are its (\d+) (\w+)s of each (\w+) of "
        r"conventions\.(\w+)\[(\w+)\] in that order",
        text,
    )
    if form:
        return {
            "kind": "forms",
            "bins": int(form.group(1)),
            "bin": form.group(2),
            "measure": form.group(3),
            "map": form.group(4),
            "section": form.group(5),
        }
    form = re.fullmatch(r"no key columns: rows follow (\w+), .*", text)
    if form:
        return {"kind": "follow", "parent": form.group(1)}
    form = re.fullmatch(
        r"no key columns: row r belongs to (\w+) row r // (\d+) with (\w+) r % \2; (.+) "
        r"are that \w+'s",
        text,
    )
    if form:
        return {
            "kind": "fan",
            "parent": form.group(1),
            "fan": int(form.group(2)),
            "extra": form.group(3),
            "keys": names_of(form.group(4)),
        }
    raise ValueError(f"unrecognised keys of {entry['table']}: {text}")


def parse_lists(clauses):
    lists = []
    for clause in clauses:
        found = re.findall(r"(\w+) = \[([a-z_]+?)(\d+)\.\.\2(\d+)\]", clause)
        fallback = re.search(r"or (\w+) when all (\w+) are null", clause)
        for out, prefix, low, high in found:
            width = len(low)
            names = [
                prefix + str(k).zfill(width) for k in range(int(low), int(high) + 1)
            ]
            instead = None
            if fallback and fallback.group(2) == prefix:
                instead = fallback.group(1)
            lists.append((out, names, instead))
    return lists


def parse_containers(text):
    head = find(
        r"the source table (\w+) is not stored: each person has the rows \(([^)]+)\) for "
        r"(\w+) in \[([^\]]+)\] unless (\w+) is non-null",
        text,
    )
    path = find(
        r"path = '([^']*)' \+ orcid \+ '([^']*)' \+ \((.+?), else container\)", text
    )
    stamps = find(r"comes from ([\w, ]+?) for ([\w, -]+?), and otherwise", text)
    members = find(r"member table: (.+?); null when there is none", text)
    field = find(r"greatest \(string order\) non-null (\w+) among the person's", text)
    names = dict(re.findall(r"'([^']*)' for ([\w-]+)", path.group(3)))
    renamed = {container: name for name, container in names.items()}
    stamp = dict(zip(names_of(stamps.group(2)), names_of(stamps.group(1))))
    sources = {}
    body = members.group(1)
    grouped = re.search(r",? and (\w+) with (\w+) ([\w, -]+?) for ([\w, -]+)$", body)
    if grouped:
        table, column = grouped.group(1), grouped.group(2)
        for value, container in zip(
            names_of(grouped.group(3)), names_of(grouped.group(4))
        ):
            sources[container] = (table, column, value)
        body = body[: grouped.start()]
    for container, table in re.findall(r"([\w-]+) (\w+)", body):
        sources[container] = (table, None, None)
    return {
        "name": head.group(1),
        "columns": names_of(head.group(2)),
        "containers": names_of(head.group(4)),
        "literal": head.group(5),
        "prefix": path.group(1),
        "separator": path.group(2),
        "renamed": renamed,
        "stamps": stamp,
        "sources": sources,
        "field": field.group(1),
    }


def parse_group_members(text):
    head, body = text.split(": ", 1)
    keys = find(r"members of a (\w+) row \(([^)]+)\)", head)
    clauses = []
    for clause in body.split("; "):
        form = re.fullmatch(
            r"(?:section )?(.+?)(?: with (null subgroup|subgroup \w+))? -> (\w+)(?: rows "
            r"(.*))?",
            clause,
        )
        if form is None:
            raise ValueError("unrecognised group_members clause: " + clause)
        rest = form.group(4) or ""
        single = re.search(
            r"single element \{(\w+): '([^']*)', (\w+): (\w+), all other fields null\}",
            rest,
        )
        mode = form.group(2) or ""
        clauses.append(
            {
                "sections": re.findall(r"[\w-]+", form.group(1)),
                "table": form.group(3),
                "by_section": "that section" in rest,
                "null": mode == "null subgroup",
                "match": mode.startswith("subgroup"),
                "single": single.groups() if single else None,
            }
        )
    return keys.group(1), names_of(keys.group(2)), clauses


class Package:
    def __init__(self, path):
        self.path = path
        with open(os.path.join(path, "schema.json")) as handle:
            self.schema = json.load(handle)
        for name in file_names(self.schema):
            plain(name)
        self.extraction = self.schema["extraction"]
        self.conventions = self.schema["alignment"]["conventions"]
        self.entries = {}
        self.layouts = {}
        self.files = {}
        for entry in self.schema["alignment"]["tables"]:
            if "columns" in entry:
                self.entries[entry["table"]] = entry
                self.layouts[entry["table"]] = parse_layout(entry)
            else:
                for item in entry["files"]:
                    packed = item["decode"].startswith("zstd decompression")
                    name = item["file"].removesuffix(".zst") if packed else item["file"]
                    self.files[name] = (item["file"], packed)
        for item in self.extraction.get("copied", []):
            self.files[item["file"]["file"]] = (item["file"]["file"], False)
        shard = find(r"& (\d+)$", self.schema["functions"]["shard"])
        self.shard_mask = int(shard.group(1))
        self.containers = parse_containers(self.extraction["containers"])
        self.containers["holder"] = next(
            name
            for name, spec in self.extraction["tables"].items()
            if any(c["name"] == self.containers["literal"] for c in spec["columns"])
        )
        self.deciders = {}
        labelled = self.conventions.get("labelled", "")
        for table, column, own, other in re.findall(
            r"(\w+)\.(\w+) (?:decides )?for (\w+) rows and their (\w+) rows", labelled
        ):
            self.deciders[own] = (table, column)
            self.deciders[other] = (table, column)
        for name, layout in self.layouts.items():
            if layout.get("parent", "") is None:
                layout["parent"] = self.counting_parent(name, layout["count"])
        tables = [entry["table"] for entry in self.schema["alignment"]["tables"]]
        for name in list(self.files) + tables + self.table_names():
            plain(name)
        self.plans = {}
        self.preloaded = {}
        self.frames = {}
        self._elements = None

    @property
    def elements(self):
        if self._elements is None:
            self._elements = Elements(self)
        return self._elements

    def table_names(self):
        names = list(self.extraction["tables"]) + [self.containers["name"]]
        for name, layout in self.layouts.items():
            if layout["kind"] not in ("dictionary", "follow"):
                names.append(name)
        return names

    def counting_parent(self, name, count):
        named = re.compile(r"\b" + re.escape(name) + r"\b")
        found = [
            table
            for table, entry in self.entries.items()
            if any(
                column["name"] == count and named.search(column.get("decode", ""))
                for column in entry["columns"]
            )
        ]
        if len(found) != 1:
            raise ValueError(f"not one table counts the rows of {name}: {found}")
        return found[0]

    def shard_of(self, codes):
        return splitmix64(codes) & U64(self.shard_mask)

    def full_path(self, name):
        return os.path.join(self.path, name)

    def small(self, path):
        return pq.ParquetFile(path).metadata.num_rows <= PRELOAD_ROWS

    def gather(self, path, columns, need):
        if self.small(path):
            if path not in self.preloaded:
                self.preloaded[path] = pq.read_table(path)
            table = self.preloaded[path]
            index = pa.array(need)
            return {
                name: table.column(name).take(index).combine_chunks()
                for name in columns
            }
        parts = {name: [] for name in columns}
        offset = 0
        schema = pq.read_schema(path)
        for batch in read_batches(path, None, columns, LOOKUP_ROWS):
            rows = batch.num_rows
            low, high = np.searchsorted(need, [offset, offset + rows])
            if high > low:
                index = pa.array(need[low:high] - offset)
                for name in columns:
                    parts[name].append(batch.column(name).take(index))
            offset += rows
        result = {}
        for name in columns:
            empty = pa.array([], schema.field(name).type)
            result[name] = pa.concat_arrays(parts[name]) if parts[name] else empty
        return result

    def resolve(self, lookups, table):
        resolved = {}
        by_path = {}
        for lookup in lookups:
            by_path.setdefault(lookup.path, []).append(lookup)
        for path, group in by_path.items():
            flats = []
            for lookup in group:
                column = table.column(lookup.index).combine_chunks()
                flat = list_parts(column)[1] if lookup.listed else column
                flats.append((lookup, column, flat))
            need = np.unique(
                np.concatenate(
                    [
                        numpy_of(flat.drop_null(), 0).astype(np.int64)
                        for _, _, flat in flats
                    ]
                )
            )
            columns = []
            for lookup in group:
                columns += [name for name in lookup.columns if name not in columns]
            values = self.gather(path, columns, need)
            for lookup, column, flat in flats:
                position = np.searchsorted(need, numpy_of(flat, 0).astype(np.int64))
                index = pa.array(position, mask=~valid_of(flat))
                for name in lookup.columns:
                    picked = values[name].take(index)
                    if lookup.listed:
                        offsets, _, valid = list_parts(column)
                        picked = make_list(offsets, picked, valid)
                    resolved[(lookup.index, name)] = picked
        return resolved

    def decode_table(self, plan, table, shared=None):
        if table is None or table.num_rows == 0:
            return
        resolved = self.resolve(plan.lookups, table)
        for start in range(0, table.num_rows, BATCH_ROWS):
            part = table.slice(start, BATCH_ROWS)
            raw = {
                name: part.column(name).combine_chunks() for name in part.column_names
            }
            rows = part.num_rows
            sliced = {key: value.slice(start, rows) for key, value in resolved.items()}
            yield plan.run(Env(raw, sliced, rows, shared))

    def decode_stream(self, plan, tables):
        chunked = any(not self.small(lookup.path) for lookup in plan.lookups)
        pending, count = [], 0
        for table in tables:
            if not chunked:
                yield from self.decode_table(plan, table)
                continue
            pending.append(table)
            count += table.num_rows
            if count >= CHUNK_ROWS:
                yield from self.decode_table(plan, pa.concat_tables(pending))
                pending, count = [], 0
        if pending:
            yield from self.decode_table(plan, pa.concat_tables(pending))

    def extraction_plan(self, name):
        if name in self.plans:
            return self.plans[name]
        spec = self.extraction["tables"][name]
        rules = {column["name"]: column.get("rule", "") for column in spec["columns"]}
        steps, lookups, known = [], [], set()
        derived = {item["column"] for item in spec.get("derived", [])}
        for column in spec["columns"]:
            step = self.extraction_step(
                column["name"], rules[column["name"]], derived, lookups
            )
            if step is not None:
                steps.append(step)
                known.add(step.out)
        for derived in sorted(spec.get("derived", []), key=lambda d: d["bit"]):
            lead = f"{derived['column']} = null when bit {derived['bit']} of "
            rule = next(rule for rule in rules.values() if rule.startswith(lead))
            step = derived_step(rule, known)
            steps.append(step)
            known.add(step.out)
        plan = Plan(steps, [step.out for step in steps], lookups)
        self.plans[name] = plan
        return plan

    def extraction_step(self, name, rule, derived, lookups):
        elements = self.elements
        dictionaries = self.extraction["dictionaries"]

        def lookup(index, dictionary, column):
            path = self.full_path(dictionaries[dictionary]["file"]["file"])
            lookups.append(Lookup(index, path, [column], False))

        form = re.fullmatch(r"(\w+) = decode_orcid\((\w+)\)", rule)
        if form:
            return orcid_step(form.group(1), form.group(2))
        form = re.fullmatch(
            r"(\w+) = (\w+) when \2 is non-null, else format_ts\((\w+)\), null when both "
            r"are null",
            rule,
        )
        if form:
            return timestamp_step(*form.groups())
        form = re.fullmatch(
            r"(\w+) = (\w+) when \2 is non-null, else format_ts\((\w+) \+ "
            r"base_ms\(decoded (\w+)\)\), null when both are null; base_ms as in "
            r"functions\.timestamp_string",
            rule,
        )
        if form:
            return timestamp_delta_step(*form.groups())
        form = re.fullmatch(
            r"(\w+) = (\w+) when non-null, else (\w+) when (\w+) = 0, else "
            r"decode_orcid\(\4\), null when \4 and \2 are null",
            rule,
        )
        if form:
            out, literal, own, column = form.groups()
            return orcid_reference_step(out, literal, column, own)
        form = re.fullmatch(
            r"(\w+) = (\w+)\.(\w+) at 0-based row (\w+); null when \4 is null", rule
        )
        if form:
            out, dictionary, column, index = form.groups()
            lookup(index, dictionary, column)
            return resolved_step(out, index, column)
        form = re.fullmatch(
            r"(\w+) = (\w+)\.(\w+) at 0-based row (\w+), each element decoded with the "
            r"external_id_element rule; null when \4 is null",
            rule,
        )
        if form:
            out, dictionary, column, index = form.groups()
            lookup(index, dictionary, column)
            return resolved_step(out, index, column, elements.decode_lists)
        form = re.fullmatch(
            r"(\w+) = (\w+) when non-null, else the (\w+) of element (\w+) \(1-based\) of "
            r"the decoded (\w+) when \4 is non-null, else null",
            rule,
        )
        if form:
            out, literal, field, position, lists = form.groups()
            return element_field_step(out, literal, position, field, lists)
        form = re.fullmatch(
            r"(\w+) = (\w+) when non-null, else (\w+) with every U\+([0-9A-F]+) replaced "
            r"by (\w+)",
            rule,
        )
        if form:
            out, literal, template, code, by = form.groups()
            return substitute_step(out, literal, template, chr(int(code, 16)), by)
        if rule == (
            "list of encoded external-id elements, decoded element by element with the "
            "external_id_element rule; null and empty lists stay as they are"
        ):
            return elements_step(name, name, elements)
        form = re.fullmatch(
            r"list of \{(\w+), (\w+), (\w+)\}: an element is \3 when \3 is non-null, else "
            r"element \2 \(1-based\) of the decoded (\w+) of member \1 \(0-based\) of the "
            r"\w+, see group_members",
            rule,
        )
        if form:
            names = form.group(1, 2, 3)
            return member_reference_step(name, names, form.group(4), elements)
        if rule == "":
            return copy_step(name)
        form = re.match(r"source (\w+), ", rule)
        if form:
            return copy_step(form.group(1))
        form = re.match(r"(\w+) = ", rule)
        if form is None:
            return None
        if form.group(1) in derived:
            return None
        raise ValueError(f"unrecognised rule for {name}: {rule}")

    def extraction_tables(self, name, shard, codes, columns):
        spec = self.extraction["tables"][name]
        plan = self.extraction_plan(name)
        files = spec["files"]
        allowed = None
        if shard is not None:
            allowed = {shard}
        if codes is not None:
            found = {int(s) for s in self.shard_of(codes)}
            allowed = found if allowed is None else allowed & found
        for item in files:
            if len(files) > 1 and allowed is not None and item["shard"] not in allowed:
                continue
            for batch in read_batches(self.full_path(item["file"]), None, columns):
                table = pa.Table.from_batches([batch])
                if codes is None and (shard is None or len(files) > 1):
                    yield table
                    continue
                own = numpy_of(table.column(plan.code), 0).astype(U64)
                keep = np.ones(len(own), dtype=bool)
                if shard is not None:
                    keep &= self.shard_of(own) == U64(shard)
                if codes is not None:
                    keep &= np.isin(own, codes)
                if keep.any():
                    yield table.filter(pa.array(keep))

    def member_paths(self, table, shard, codes):
        files = self.extraction["tables"][table]["files"]
        allowed = None
        if shard is not None:
            allowed = {shard}
        if codes is not None:
            found = {int(s) for s in self.shard_of(codes)}
            allowed = found if allowed is None else allowed & found
        chosen = []
        for item in files:
            if len(files) > 1 and allowed is not None and item["shard"] not in allowed:
                continue
            chosen.append(self.full_path(item["file"]))
        return chosen

    def extraction_batches(self, name, shard, codes):
        if name == self.containers["name"]:
            yield from self.container_batches(shard, codes)
            return
        plan = self.extraction_plan(name)
        if any(step.kind in ("max", "lists") for step in plan.steps):
            yield from self.group_batches(name, shard, codes)
            return
        columns = [c for c in plan.reads() if not c.startswith("__")]
        yield from self.decode_stream(
            plan, self.extraction_tables(name, shard, codes, columns)
        )

    def member_tables(self, specs, chunk, code, bound, cursors, plans):
        codes = np.unique(numpy_of(chunk.column(code), 0).astype(U64))
        decoded = {}
        for table in specs:
            raw = cursors[table].below(bound, codes)
            if raw is None:
                continue
            decoded[table] = collect(self.decode_table(plans[table], raw))
        return decoded

    def group_batches(self, name, shard, codes):
        plan = self.extraction_plan(name)
        _, keys, clauses = parse_group_members(self.extraction["group_members"])
        fields = {s.kind: s.field for s in plan.steps if s.kind in ("max", "lists")}
        section, group, subgroup = keys[1:]
        specs = {}
        for clause in clauses:
            wanted = specs.setdefault(clause["table"], [group, fields["max"]])
            extra = (
                [fields["lists"]] if clause["single"] is None else [clause["single"][3]]
            )
            extra += [section] if clause["by_section"] else []
            extra += [subgroup] if clause["match"] else []
            wanted += [item for item in extra if item not in wanted]
        plans, cursors = {}, {}
        for table, outputs in specs.items():
            base = self.extraction_plan(table)
            plans[table] = base.project(outputs, [base.code])
            reads = plans[table].reads()
            paths = self.member_paths(table, shard, codes)
            cursors[table] = Cursor(paths, reads, base.code)
        columns = [c for c in plan.reads() if not c.startswith("__")]
        tables = self.extraction_tables(name, shard, codes, columns)
        context = (keys, clauses, fields, specs, plans, cursors)
        for chunk, bound in person_chunks(tables, plan.code, CHUNK_ROWS >> 1):
            yield from self.decode_table(
                plan, *self.group_members(chunk, bound, plan.code, context)
            )

    def group_members(self, chunk, bound, code, context):
        keys, clauses, fields, specs, plans, cursors = context
        section, group, subgroup = keys[1:]
        decoded = self.member_tables(specs, chunk, code, bound, cursors, plans)
        members = []
        for index, clause in enumerate(clauses):
            table = decoded.get(clause["table"])
            if table is None or table.num_rows == 0:
                continue
            if clause["by_section"]:
                allowed = pa.array(clause["sections"])
                table = table.filter(pc.is_in(table.column(section), value_set=allowed))
            if clause["match"]:
                table = table.filter(pc.is_valid(table.column(subgroup)))
            rows = table.num_rows
            if clause["single"] is not None:
                kind_name, kind, value_name, value_column = clause["single"]
                arrays = []
                for field in self.elements.type:
                    if field.name == kind_name:
                        arrays.append(pa.repeat(pa.scalar(kind), rows))
                    elif field.name == value_name:
                        arrays.append(table.column(value_column).combine_chunks())
                    else:
                        arrays.append(pa.nulls(rows, field.type))
                flat = pa.StructArray.from_arrays(
                    arrays, fields=list(self.elements.type)
                )
                lists = make_list(np.arange(rows + 1), flat, np.ones(rows, dtype=bool))
            else:
                lists = table.column(fields["lists"])
            if clause["by_section"]:
                sections = table.column(section)
            else:
                sections = pa.repeat(pa.scalar(clause["sections"][0]), rows)
            if clause["match"]:
                subgroups = pc.cast(table.column(subgroup), pa.int64())
            else:
                subgroups = pa.repeat(pa.scalar(0, pa.int64()), rows)
            code_column = plans[clause["table"]].code
            members.append(
                pa.table(
                    {
                        "clause": pa.repeat(pa.scalar(index, pa.int64()), rows),
                        "code": table.column(code_column),
                        "section": sections,
                        "group": pc.cast(table.column(group), pa.int64()),
                        "subgroup": subgroups,
                        "max": table.column(fields["max"]),
                        "lists": lists,
                    }
                )
            )
        return self.attach_members(chunk, code, members, keys, clauses)

    def attach_members(self, chunk, code, members, keys, clauses):
        section, group, subgroup = keys[1:]
        rows = chunk.num_rows
        names = ["clause", "code", "section", "group", "subgroup"]
        sections = chunk.column(section).combine_chunks()
        subgroups = chunk.column(subgroup).combine_chunks()
        given = valid_of(subgroups)
        chosen = np.full(rows, -1, dtype=np.int64)
        for index, clause in enumerate(clauses):
            allowed = pa.array(clause["sections"])
            applies = numpy_of(pc.is_in(sections, value_set=allowed), False)
            applies &= chosen < 0
            if clause["null"]:
                applies &= ~given
            if clause["match"]:
                applies &= given
            chosen[applies] = index
        matched = np.array([clause["match"] for clause in clauses] + [False])
        own = numpy_of(pc.cast(subgroups, pa.int64()), 0)
        mine = pa.table(
            {
                "clause": pa.array(chosen),
                "code": chunk.column(code),
                "section": sections,
                "group": pc.cast(chunk.column(group), pa.int64()),
                "subgroup": pa.array(np.where(matched[chosen], own, 0)),
                "row": pa.array(np.arange(rows)),
            }
        )
        element_list = pa.list_(pa.field("item", self.elements.type, nullable=False))
        order = np.zeros(0, dtype=np.int64)
        if members:
            table = pa.concat_tables([part.drop_columns(["lists"]) for part in members])
            table = table.append_column("position", pa.array(np.arange(table.num_rows)))
            order = pc.sort_indices(
                table, sort_keys=[(n, "ascending") for n in names + ["position"]]
            )
            table = table.take(order)
            order = order.to_numpy()
            table = table.append_column("slot", pa.array(np.arange(table.num_rows)))
            runs = table.group_by(names).aggregate([("slot", "min"), ("max", "max")])
            joined = mine.join(runs, names, join_type="left outer").sort_by("row")
            start = joined.column("slot_min").combine_chunks()
            largest = joined.column("max_max").combine_chunks()
            chunks = [
                piece for part in members for piece in part.column("lists").chunks
            ]
            lists = pa.chunked_array(chunks, element_list).combine_chunks()
        else:
            start = pa.nulls(rows, pa.int64())
            largest = pa.nulls(rows, pa.string())
            lists = pa.array([], element_list)
        offsets, flat, _ = list_parts(lists)
        result = chunk.append_column("__start", start).append_column("__max", largest)
        return result, (offsets, flat, order)

    def container_batches(self, shard, codes):
        spec = self.containers
        plan = self.extraction_plan(self.containers["holder"])
        person = next(step.out for step in plan.steps if step.reads == [plan.code])
        stamps = spec["stamps"]
        project = plan.project([person], [plan.code])
        reads = project.reads() + list(stamps.values()) + [spec["literal"]]
        containers = spec["containers"]
        count = len(containers)
        tables = {}
        for container, (table, column, value) in spec["sources"].items():
            tables.setdefault(table, [spec["field"]] + ([column] if column else []))
        plans, cursors = {}, {}
        for table, outputs in tables.items():
            base = self.extraction_plan(table)
            plans[table] = base.project(outputs, [base.code])
            paths = self.member_paths(table, shard, codes)
            cursors[table] = Cursor(paths, plans[table].reads(), base.code)
        source = self.extraction_tables(spec["holder"], shard, codes, reads)
        rows = (CHUNK_ROWS >> 1) // count
        for chunk, bound in person_chunks(source, plan.code, rows):
            decoded = collect(self.decode_table(project, chunk))
            if decoded is None:
                continue
            orcids = decoded.column(person).combine_chunks()
            own = numpy_of(chunk.column(plan.code), 0).astype(U64)
            persons = len(own)
            members = self.member_tables(
                tables, chunk, plan.code, bound, cursors, plans
            )
            keys, values = [], []
            for position, container in enumerate(containers):
                if container in stamps:
                    continue
                table, column, value = spec["sources"][container]
                found = members.get(table)
                if found is None or found.num_rows == 0:
                    continue
                if column is not None:
                    found = found.filter(pc.equal(found.column(column), value))
                index = np.searchsorted(
                    own, numpy_of(found.column(plans[table].code), 0)
                )
                keys.append(index * count + position)
                values.append(found.column(spec["field"]))
            dense = np.full(persons * count, -1, dtype=np.int64)
            largest = pa.array([], pa.string())
            if keys:
                grouped = (
                    pa.table(
                        {
                            "key": pa.array(np.concatenate(keys)),
                            "value": pa.chunked_array(
                                [v for value in values for v in value.chunks],
                                pa.string(),
                            ),
                        }
                    )
                    .group_by("key")
                    .aggregate([("value", "max")])
                )
                dense[numpy_of(grouped.column("key"), 0)] = np.arange(grouped.num_rows)
                largest = grouped.column("value_max").combine_chunks()
            literal = chunk.column(spec["literal"]).combine_chunks()
            regular = ~valid_of(literal)
            people = np.repeat(np.flatnonzero(regular), count)
            slots = np.tile(np.arange(count), int(regular.sum()))
            stamp_arrays = []
            for container in containers:
                if container in stamps:
                    column = chunk.column(stamps[container]).combine_chunks()
                    ms = numpy_of(pc.cast(column, pa.int64()), 0)
                    stamp_arrays.append(timestamp_strings(ms, valid_of(column)))
            sources = pa.concat_arrays([largest] + stamp_arrays)
            stamp_slot = {
                c: i for i, c in enumerate(c for c in containers if c in stamps)
            }
            pick = np.empty(len(people), dtype=np.int64)
            for position, container in enumerate(containers):
                at = slots == position
                if container in stamps:
                    base = len(largest) + stamp_slot[container] * persons
                    pick[at] = base + people[at]
                else:
                    pick[at] = dense[people[at] * count + position]
            stamped = sources.take(pa.array(pick, mask=pick < 0))
            names = pa.array(containers)
            paths = pa.array([spec["renamed"].get(c, c) for c in containers])
            slot_index = pa.array(slots)
            path_values = pc.binary_join_element_wise(
                pa.scalar(spec["prefix"]),
                orcids.take(pa.array(people)),
                pa.scalar(spec["separator"]),
                paths.take(slot_index),
                "",
            )
            literal_offsets, literal_flat, _ = list_parts(literal)
            literal_people = np.repeat(np.arange(persons), np.diff(literal_offsets))
            out_names = spec["columns"]
            regular_part = [names.take(slot_index), path_values, stamped]
            literal_part = [literal_flat.field(n) for n in out_names[1:]]
            everyone = np.concatenate([people, literal_people])
            order = pa.array(np.argsort(everyone, kind="stable"))
            arrays = [orcids.take(pa.array(everyone)).take(order)]
            for left, right in zip(regular_part, literal_part):
                arrays.append(
                    pa.concat_arrays([left, right.cast(pa.string())]).take(order)
                )
            table = pa.table(dict(zip(out_names, arrays)))
            yield from table.to_batches(max_chunksize=BATCH_ROWS)

    def stored_names(self, name):
        return [column["name"] for column in self.entries[name]["columns"]]

    def shard_parts(self, name, shard):
        entry = self.entries[name]
        paths = [self.full_path(item["file"]) for item in entry["files"]]
        if len(paths) > 1:
            split = re.escape(name) + r"-(\d+)\.parquet"
            owned = {
                int(must(split, item["file"]).group(1)): path
                for item, path in zip(entry["files"], paths)
            }
            if len(owned) != len(paths):
                raise ValueError(f"{name} has two files for one shard")
            chosen = sorted(owned) if shard is None else [shard]
            return [(owned[k], None) for k in chosen]
        if entry.get("rows_per_shard") and shard is not None:
            groups = shard_row_groups(paths[0], entry["rows_per_shard"])
            return [(paths[0], groups[shard])]
        return [(paths[0], None)]

    def read_shard(self, name, shard, columns):
        parts = []
        for path, groups in self.shard_parts(name, shard):
            handle = pq.ParquetFile(path)
            schema = handle.schema_arrow
            if groups is None:
                parts.append(handle.read(columns=columns, use_threads=False))
            elif groups:
                parts.append(
                    handle.read_row_groups(groups, columns=columns, use_threads=False)
                )
        if not parts:
            return pa.schema([schema.field(c) for c in columns]).empty_table()
        return pa.concat_tables(parts)

    def frame(self, name, shard, columns):
        key = (name, shard, tuple(columns))
        if key in self.frames:
            return self.frames[key]
        stored = self.stored_names(name)
        own = [c for c in columns if c in stored]
        result = {}
        if own:
            table = self.read_shard(name, shard, own)
            for column in own:
                result[column] = table.column(column).combine_chunks()
        rest = [c for c in columns if c not in stored]
        if rest:
            layout = self.layouts[name]
            index = pa.array(self.parent_rows(name, shard))
            parent = self.frame(layout["parent"], shard, rest)
            for column in rest:
                result[column] = parent[column].take(index)
        self.frames[key] = result
        return result

    def subset_rows(self, name, shard):
        layout = self.layouts[name]
        key = ("subset", name, shard)
        if key not in self.frames:
            values = self.frame(layout["parent"], shard, [layout["column"]])
            values = values[layout["column"]]
            if layout["value"] is None:
                mask = numpy_of(values, False).astype(bool)
            else:
                decode = self.entries[layout["parent"]]["columns"]
                text = next(
                    c["decode"] for c in decode if c["name"] == layout["column"]
                )
                listed = must(r"index into conventions\.(\w+)", text).group(1)
                code = self.conventions[listed].index(layout["value"])
                mask = valid_of(values) & (numpy_of(values, 0) == code)
            self.frames[key] = np.flatnonzero(mask)
        return self.frames[key]

    def run_rows(self, name, shard):
        layout = self.layouts[name]
        key = ("runs", name, shard)
        if key not in self.frames:
            values = self.frame(layout["parent"], shard, layout["columns"])
            length = len(values[layout["columns"][0]])
            change = np.zeros(length, dtype=bool)
            change[:1] = True
            for column in layout["columns"]:
                data = numpy_of(values[column], 0)
                change[1:] |= data[1:] != data[:-1]
            self.frames[key] = np.flatnonzero(change)
        return self.frames[key]

    def parent_rows(self, name, shard):
        layout = self.layouts[name]
        kind = layout["kind"]
        if kind == "owns":
            counts = self.frame(layout["parent"], shard, [layout["count"]])[
                layout["count"]
            ]
            counts = numpy_of(counts, 0).astype(np.int64)
            return np.repeat(np.arange(len(counts)), counts)
        if kind == "subset":
            return self.subset_rows(name, shard)
        if kind == "runs":
            return self.run_rows(name, shard)
        raise ValueError(f"{name} rows have no parent rows")

    def key_names(self, name):
        layout = self.layouts[name]
        kind = layout["kind"]
        if kind in ("owns", "subset", "fan"):
            return layout["keys"]
        if kind == "runs":
            return layout["columns"]
        if kind in ("segments", "cells"):
            return self.key_names(layout["parent"])
        return []

    def step_for(self, name, column):
        plan = self.aligned_plan(name)
        for step in plan.steps:
            if step.out == column:
                return step
        return self.step_for(self.layouts[name]["parent"], column)

    def aligned_plan(self, name):
        if name in self.plans:
            return self.plans[name]
        layout = self.layouts[name]
        kind = layout["kind"]
        keys = self.key_names(name)
        steps = [self.step_for(layout["parent"], key) for key in keys]
        known = set(keys)
        consumed = set()
        lookups = []
        extra = []
        finish = None
        if kind == "cells":
            consumed = {layout["measured_bin"], layout["vector"]}
            steps.append(passthrough_step(layout["measure"], layout["measure"]))
            columns = self.entries[name]["columns"]
            text = next(c["decode"] for c in columns if c["name"] == layout["vector"])
            target = find(r"^row index into (\w+)\b", text).group(1)
            vector_columns = self.stored_names(target)
            path = self.full_path(self.entries[target]["files"][0]["file"])
            lookups.append(Lookup(layout["vector"], path, vector_columns, False))
            extra = [layout["measured_bin"]]
            finish = self.cell_finish(layout, keys, vector_columns)
        if kind == "fan":
            steps.append(passthrough_step(layout["extra"], layout["extra"]))
        hidden = set()
        for _, names, _ in layout.get("lists", []):
            hidden.update(names)
        for column in self.entries[name]["columns"]:
            if column["name"] in consumed:
                continue
            for step in self.aligned_steps(name, column, known, lookups):
                steps.append(step)
                known.add(step.out)
        for out, names, instead in layout.get("lists", []):
            steps.append(list_step(out, names, instead))
        outputs = [step.out for step in steps if step.out not in hidden]
        plan = Plan(steps, outputs, lookups, finish, extra)
        self.plans[name] = plan
        return plan

    def aligned_steps(self, name, column, known, lookups):
        text = column["decode"]
        column_name = column["name"]
        if text == "ORCID code, see conventions.orcid_code":
            return [orcid_step(column_name, column_name)]
        if text.startswith("new: "):
            return []
        form = re.fullmatch(r"index into conventions\.(\w+)", text)
        if form:
            values = pa.array(self.conventions[form.group(1)])

            def run(env):
                return values.take(env.raw[column_name])

            return [Step(column_name, [column_name], [], run)]
        form = re.fullmatch(
            r"row (index|indices) into (\w+)\.parquet(?:; (.+) are that row's)?", text
        )
        if form:
            target = form.group(2)
            columns = self.stored_names(target)
            outputs = names_of(form.group(3)) if form.group(3) else [column_name]
            if not form.group(3) and len(columns) != 1:
                raise ValueError("ambiguous lookup: " + text)
            path = self.full_path(self.entries[target]["files"][0]["file"])
            picked = outputs if form.group(3) else columns
            lookups.append(
                Lookup(column_name, path, picked, form.group(1) == "indices")
            )
            return [
                Step(out, [column_name], [], self.resolved_run(column_name, source))
                for out, source in zip(outputs, picked)
            ]
        if text.startswith(("as in the source", "source ")):
            return [copy_step(column_name)]
        if re.match(r"(?:\w+\[k\], )?rounded|remainder", text):
            fill = re.search(
                r"null means equal to (?:the decoded |this row's )?(\w+)", text
            )
            if fill is None:
                return [copy_step(column_name)]
            reference = fill.group(1)
            labelled_only = "for labelled mentions" in text
            if labelled_only and name not in self.deciders:
                raise ValueError("no labelled rule for " + name)

            def run(env):
                value = env.raw[column_name]
                mask = ~valid_of(value)
                if labelled_only:
                    mask &= env.raw["__labelled"].to_numpy(zero_copy_only=False)
                return pc.if_else(pa.array(mask), env.out[reference], value)

            reads = [column_name] + (["__labelled"] if labelled_only else [])
            return [Step(column_name, reads, [reference], run)]
        raise ValueError(f"unrecognised decode for {name}.{column_name}: {text}")

    @staticmethod
    def resolved_run(index, column):
        return lambda env: env.resolved[(index, column)]

    def cell_finish(self, layout, keys, vector_columns):
        bins = layout["bins"]
        names = keys + [layout["measure"]]

        def finish(env):
            rows = env.rows
            repeat = pa.array(np.repeat(np.arange(rows), bins))
            result = {name: env.out[name].take(repeat) for name in names}
            bin_values = np.tile(np.arange(bins), rows)
            measured_bin = env.raw[layout["measured_bin"]]
            measured = np.repeat(valid_of(measured_bin), bins)
            chosen = np.repeat(numpy_of(measured_bin, 0).astype(np.int64), bins)
            vectors = np.stack(
                [
                    numpy_of(env.resolved[(layout["vector"], c)], np.nan).astype(
                        np.float32
                    )
                    for c in vector_columns
                ],
                axis=1,
            ).ravel()
            onehot = (bin_values == chosen).astype(np.float32)
            result[layout["bin"]] = pa.array(bin_values.astype(np.uint8))
            result[layout["measured"]] = pa.array(measured)
            result[layout["p"]] = pa.array(np.where(measured, onehot, vectors))
            result[layout["p_internal"]] = pa.array(vectors)
            return pa.RecordBatch.from_pydict(result)

        return finish

    def aligned_tables(self, name, shard, codes, plan, rows=BATCH_ROWS):
        layout = self.layouts[name]
        kind = layout["kind"]
        stored = self.stored_names(name)
        reads = plan.reads()
        made = (
            {layout.get("measure"), layout.get("extra")}
            if kind in ("cells", "fan")
            else set()
        )
        own = [c for c in reads if c in stored]
        if kind == "segments" and layout["marker"] not in own:
            own.append(layout["marker"])
        decider = self.deciders.get(name)
        if decider and decider[0] == name and decider[1] not in own:
            own.append(decider[1])
        inherit = [c for c in reads if c not in stored and c not in made]
        inherit = [c for c in inherit if not c.startswith("__")]
        wanted = list(inherit)
        if decider and decider[0] != name:
            if decider[0] != layout.get("parent"):
                raise ValueError(f"labelled decider of {name} is not its parent")
            wanted.append(decider[1])
        index_of = self.batch_index(name, shard, wanted)
        frame = self.frame(layout["parent"], shard, wanted) if wanted else {}
        offset = 0
        for path, groups in self.shard_parts(name, shard):
            for batch in read_batches(path, groups, own, rows):
                count = batch.num_rows
                table = pa.Table.from_batches([batch])
                index = index_of(batch, offset)
                offset += count
                if index is not None:
                    taken = pa.array(index)
                    for column in inherit:
                        table = table.append_column(column, frame[column].take(taken))
                    if kind == "cells":
                        starts, _, firsts, flat = self.cell_bounds(name, shard)
                        within = np.arange(offset - count, offset) - starts[index]
                        measure = flat.take(pa.array(firsts[index] + within))
                        table = table.append_column(layout["measure"], measure)
                    if kind == "fan":
                        cluster = np.arange(offset - count, offset) % layout["fan"]
                        table = table.append_column(
                            layout["extra"], pa.array(cluster.astype(np.uint8))
                        )
                if decider:
                    if decider[0] == name:
                        flags = valid_of(batch.column(decider[1]))
                    else:
                        flags = valid_of(frame[decider[1]].take(pa.array(index)))
                    table = table.append_column("__labelled", pa.array(flags))
                if codes is not None:
                    own_codes = numpy_of(table.column(plan.code), 0).astype(U64)
                    keep = np.isin(own_codes, codes)
                    if not keep.any():
                        continue
                    table = table.filter(pa.array(keep))
                yield table

    def batch_index(self, name, shard, wanted):
        layout = self.layouts[name]
        kind = layout["kind"]
        if kind in ("stored", "forms", "follow"):
            return lambda batch, offset: None
        if kind == "owns":
            counts = self.frame(layout["parent"], shard, [layout["count"]])[
                layout["count"]
            ]
            ends = np.cumsum(numpy_of(counts, 0).astype(np.int64))

            def owned(batch, offset):
                rows = np.arange(offset, offset + batch.num_rows)
                return np.searchsorted(ends, rows, "right")

            return owned
        if kind == "cells":
            ends = self.cell_bounds(name, shard)[1]

            def celled(batch, offset):
                rows = np.arange(offset, offset + batch.num_rows)
                return np.searchsorted(ends, rows, "right")

            return celled
        if kind in ("subset", "runs"):
            mapping = (
                self.subset_rows(name, shard)
                if kind == "subset"
                else self.run_rows(name, shard)
            )

            def mapped(batch, offset):
                return mapping[offset : offset + batch.num_rows]

            return mapped
        if kind == "fan":
            return lambda batch, offset: (
                np.arange(offset, offset + batch.num_rows) // layout["fan"]
            )
        if kind == "segments":
            state = {"carry": 0}

            def segmented(batch, offset):
                ends = ~valid_of(batch.column(layout["marker"]))
                index = state["carry"] + np.cumsum(ends) - ends
                state["carry"] += int(ends.sum())
                return index

            return segmented
        raise ValueError("unknown layout " + kind)

    def cell_bounds(self, name, shard):
        key = ("cells", name, shard)
        if key not in self.frames:
            layout = self.layouts[name]
            parent = layout["parent"]
            step = self.step_for(parent, layout["section"])
            raw = self.frame(parent, shard, step.reads)
            env = Env(raw, {}, len(raw[step.reads[0]]))
            sections = step.run(env)
            listed = self.conventions[layout["map"]]
            ordered = list(listed)
            lengths = np.array([len(listed[s]) for s in ordered], dtype=np.int64)
            position = section_positions(sections, ordered, layout["map"])
            counts = lengths[position]
            ends = np.cumsum(counts)
            firsts = np.concatenate([[0], np.cumsum(lengths)])[position]
            flat = pa.array([m for s in ordered for m in listed[s]])
            self.frames[key] = (ends - counts, ends, firsts, flat)
        return self.frames[key]

    def aligned_batches(self, name, shard, codes):
        layout = self.layouts[name]
        plan = self.aligned_plan(name)
        if layout["kind"] == "forms":
            yield from self.form_batches(name, plan)
            return
        tables = self.aligned_tables(name, shard, codes, plan)
        yield from self.decode_stream(plan, tables)

    def form_batches(self, name, plan):
        layout = self.layouts[name]
        follower = next(
            n
            for n, other in self.layouts.items()
            if other["kind"] == "follow" and other["parent"] == name
        )
        value_plan = self.aligned_plan(follower)
        value_tables = self.aligned_tables(follower, None, None, value_plan)
        values = Rechunk(self.decode_stream(value_plan, value_tables))
        listed = self.conventions[layout["map"]]
        ordered = list(listed)
        lengths = np.array([len(listed[s]) for s in ordered], dtype=np.int64)
        firsts = np.concatenate([[0], np.cumsum(lengths)])
        flat = pa.array([m for s in ordered for m in listed[s]])
        bins = layout["bins"]
        tables = self.aligned_tables(name, None, None, plan, BATCH_ROWS >> 5)
        for batch in self.decode_stream(plan, tables):
            sections = batch.column(layout["section"])
            position = section_positions(sections, ordered, layout["map"])
            counts = lengths[position] * bins
            total = int(counts.sum())
            repeat = np.repeat(np.arange(batch.num_rows), counts)
            within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
            taken = pa.array(repeat)
            result = {n: batch.column(n).take(taken) for n in batch.schema.names}
            measure = firsts[position][repeat] + within // bins
            result[layout["measure"]] = flat.take(pa.array(measure))
            result[layout["bin"]] = pa.array((within % bins).astype(np.uint8))
            chunk = values.take(total)
            for column in chunk.column_names:
                result[column] = chunk.column(column).combine_chunks()
            yield pa.RecordBatch.from_pydict(result)

    def table_shards(self, name):
        if name in self.layouts:
            entry = self.entries[name]
            return (
                list(range(len(entry["rows_per_shard"])))
                if entry.get("rows_per_shard")
                else [None]
            )
        return [None]

    def batches(self, name, shard=None, persons=None):
        codes = None
        if persons is not None:
            converted = [
                orcid_code(p) if isinstance(p, str) else int(p) for p in persons
            ]
            codes = np.unique(np.array(converted, dtype=U64))
        if name in self.extraction["tables"] or name == self.containers["name"]:
            yield from self.extraction_batches(name, shard, codes)
            return
        if name not in self.layouts or self.layouts[name]["kind"] in (
            "dictionary",
            "follow",
        ):
            raise KeyError("not a decodable table: " + name)
        shards = self.table_shards(name)
        if shard is not None:
            if shards == [None]:
                raise ValueError(f"{name} is not split into shards")
            shards = [shard]
        if codes is not None and self.aligned_plan(name).code is None:
            raise ValueError(f"{name} is not keyed by person")
        for current in shards:
            if (
                codes is not None
                and current is not None
                and not (self.shard_of(codes) == U64(current)).any()
            ):
                continue
            self.frames = {}
            yield from self.aligned_batches(name, current, codes)
        self.frames = {}

    def file_bytes(self, name):
        stored, packed = self.files[name]
        with open(self.full_path(stored), "rb") as handle:
            data = handle.read()
        if packed:
            return zstandard.ZstdDecompressor().decompressobj().decompress(data)
        return data

    def row_count(self, name):
        if name in self.extraction["tables"]:
            return sum(
                item["rows"] for item in self.extraction["tables"][name]["files"]
            )
        if name == self.containers["name"]:
            holder = self.extraction["tables"][self.containers["holder"]]
            path = self.full_path(holder["files"][0]["file"])
            column = pq.read_table(path, columns=[self.containers["literal"]]).column(0)
            lengths = pc.list_value_length(column.combine_chunks())
            listed = int(pc.sum(lengths).as_py() or 0)
            return listed + lengths.null_count * len(self.containers["containers"])
        layout = self.layouts[name]
        if layout["kind"] == "cells":
            return self.entries[name]["rows"] * layout["bins"]
        if layout["kind"] == "forms":
            follower = next(
                n
                for n, other in self.layouts.items()
                if other["kind"] == "follow" and other["parent"] == name
            )
            return self.entries[follower]["rows"]
        return self.entries[name]["rows"]


def section_positions(sections, ordered, listed):
    position = pc.index_in(sections, value_set=pa.array(ordered))
    if position.null_count:
        raise ValueError(f"a section is not in conventions.{listed}")
    return position.to_numpy(zero_copy_only=False)


def list_step(out, names, instead):
    def run(env):
        values = np.stack([numpy_of(env.out[n], np.nan) for n in names], axis=1)
        if instead is not None:
            valid = np.stack([valid_of(env.out[n]) for n in names], axis=1)
            fallback = env.out[instead].values.to_numpy(zero_copy_only=False)
            fallback = fallback.reshape(-1, len(names))
            values = np.where(valid.any(axis=1)[:, None], values, fallback)
        values = values.astype(np.float32)
        kind = pa.list_(pa.field("item", pa.float32(), nullable=False), len(names))
        return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), type=kind)

    needs = list(names) + ([instead] if instead else [])
    return Step(out, [], needs, run)


def batches(package, table, shard=None, persons=None):
    source = package if isinstance(package, Package) else Package(package)
    yield from source.batches(table, shard, persons)


def write_table(package, name, out_dir, shard=None):
    os.makedirs(out_dir, exist_ok=True)
    if name in package.files:
        target = os.path.join(out_dir, name)
        with open(target + ".part", "wb") as handle:
            handle.write(package.file_bytes(name))
        os.replace(target + ".part", target)
        return target
    stem = name if shard is None else f"{name}-{shard}"
    target = os.path.join(out_dir, stem + ".parquet")
    writer, schema, pending, count = None, None, [], 0

    def flush():
        nonlocal writer, schema
        table = pa.Table.from_batches(pending)
        if writer is None:
            schema = table.schema
            writer = pq.ParquetWriter(target + ".part", schema, compression="zstd")
        writer.write_table(table.cast(schema), row_group_size=WRITE_ROWS)

    for batch in package.batches(name, shard):
        pending.append(batch)
        count += batch.num_rows
        if count >= WRITE_ROWS:
            flush()
            pending, count = [], 0
    if pending:
        flush()
    if writer is None:
        pq.write_table(pa.table({}), target + ".part", compression="zstd")
    else:
        writer.close()
    os.replace(target + ".part", target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="decode an orcid-snapshot package")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("tables", help="list the decodable tables and files")
    listing.add_argument("package", help="package directory holding schema.json")
    decoding = commands.add_parser("decode", help="write one decoded table as Parquet")
    decoding.add_argument("package", help="package directory holding schema.json")
    decoding.add_argument("table", help="table or file name, as listed by tables")
    decoding.add_argument("out_dir", help="directory for the decoded output")
    decoding.add_argument(
        "--shard", type=int, default=None, help="decode one shard only"
    )
    args = parser.parse_args(argv)
    package = Package(args.package)
    if args.command == "tables":
        for name in package.table_names():
            print(f"{name}\t{package.row_count(name)}")
        for name in package.files:
            print(f"{name}\tfile")
        return 0
    print(write_table(package, args.table, args.out_dir, args.shard))
    return 0


if __name__ == "__main__":
    sys.exit(main())
