import json

from trialx.scoring import aggregate, f1_from_counts, parse_prediction, score, score_example


def make_reference():
    return {
        "study_type": "INTERVENTIONAL",
        "intervention_types": ["DEVICE"],
        "interventions": ["Deep Brain Stimulation"],
        "conditions": ["Parkinson Disease", "Tremor"],
    }


def test_perfect_prediction_scores_one():
    reference = make_reference()
    metrics = score([json.dumps(reference)], [reference])
    assert metrics["overall"] == 1.0
    assert metrics["valid_json_rate"] == 1.0


def test_normalization_ignores_case_and_punctuation():
    reference = make_reference()
    prediction = json.dumps({
        "study_type": "interventional",
        "intervention_types": ["device"],
        "interventions": ["deep-brain stimulation"],
        "conditions": ["parkinson disease", "TREMOR"],
    })
    assert score([prediction], [reference])["overall"] == 1.0


def test_unparseable_output_counts_as_empty_prediction():
    reference = make_reference()
    metrics = score(["sorry, I cannot help"], [reference])
    assert metrics["valid_json_rate"] == 0.0
    assert metrics["conditions_f1"] == 0.0
    assert metrics["examples"] == 1


def test_json_wrapped_in_extra_text_is_parsed():
    parsed, parsed_ok = parse_prediction('Here you go: {"study_type": "OBSERVATIONAL"} done')
    assert parsed_ok
    assert parsed["study_type"] == "OBSERVATIONAL"


def test_braces_after_the_answer_do_not_break_parsing():
    reply = '{"study_type": "INTERVENTIONAL"}\n\nNote: names are copied {verbatim} from the text.'
    parsed, parsed_ok = parse_prediction(reply)
    assert parsed_ok
    assert parsed["study_type"] == "INTERVENTIONAL"


def test_first_answer_wins_when_the_model_repeats_itself():
    first = '{"study_type": "INTERVENTIONAL", "conditions": ["Stroke"]}'
    second = '{"study_type": "OBSERVATIONAL", "conditions": []}'
    parsed, parsed_ok = parse_prediction(first + "\n" + second)
    assert parsed_ok
    assert parsed["conditions"] == ["Stroke"]


def test_object_without_answer_keys_is_skipped():
    parsed, parsed_ok = parse_prediction('{"note": "draft"} final: {"study_type": "OBSERVATIONAL"}')
    assert parsed_ok
    assert parsed == {"study_type": "OBSERVATIONAL"}


def test_object_nested_in_a_truncated_answer_is_not_valid():
    # Cut off at max_new_tokens: the inner object decodes, but it is not an answer.
    parsed, parsed_ok = parse_prediction('{"study_type": "INTERVENTIONAL", "meta": {"source": "text"}, "cond')
    assert not parsed_ok
    assert parsed == {}


def test_partial_overlap_f1():
    reference = make_reference()
    # one of two conditions right, plus one wrong condition: P = 1/2, R = 1/2, F1 = 0.5
    prediction = json.dumps({**reference, "conditions": ["Tremor", "Epilepsy"]})
    assert abs(score([prediction], [reference])["conditions_f1"] - 0.5) < 1e-9


def test_empty_reference_and_empty_prediction_is_perfect():
    assert f1_from_counts(0, 0, 0) == 1.0
    assert f1_from_counts(0, 1, 0) == 0.0


def test_aggregate_of_example_scores_matches_score():
    reference = make_reference()
    predictions = [
        json.dumps(reference),
        json.dumps({**reference, "conditions": ["Tremor", "Epilepsy"]}),
        "not json",
    ]
    references = [reference, reference, reference]
    example_scores = [score_example(p, r) for p, r in zip(predictions, references, strict=True)]
    assert aggregate(example_scores) == score(predictions, references)


def test_score_example_counts_one_reply():
    reference = make_reference()
    example_score = score_example(json.dumps({**reference, "conditions": ["Tremor", "Epilepsy"]}), reference)
    assert example_score["parsed_ok"]
    assert example_score["study_type_correct"]
    assert example_score["counts"]["conditions"] == {"tp": 1, "fp": 1, "fn": 1}
    assert example_score["counts"]["interventions"] == {"tp": 1, "fp": 0, "fn": 0}
