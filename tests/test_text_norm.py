import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jatayu.text_norm import NormConfig, TextNormalizer, script_profile  # noqa: E402


def test_user_example():
    n = TextNormalizer(NormConfig(spelling_map={"aadhar": "aadhaar"}))
    src = "जी सर, Digital KYC के लिए PAN और Aadhaar verification लगेगा, और income proof के लिए bank statement चाहिए होगा।"
    assert n(src) == (
        "जी सर digital kyc के लिए pan और aadhaar verification लगेगा और income proof "
        "के लिए bank statement चाहिए होगा"
    )


def test_spelling_map_and_apostrophe():
    n = TextNormalizer(NormConfig(spelling_map={"aadhar": "aadhaar"}))
    assert n("Aadhar card don't ’quoted’") == "aadhaar card don't quoted"


def test_digits_policy():
    assert TextNormalizer(NormConfig(digits="keep"))("५ लाख") == "5 लाख"
    r = TextNormalizer(NormConfig(digits="drop")).normalize("५ लाख")
    assert r.text is None and r.reason == "has_digit"


def test_unknown_char_policies():
    n = TextNormalizer(NormConfig(unknown_chars="drop_utt"))
    assert n.normalize("price ₹500").reason == "unknown_char"
    assert n.unknown_char_counts["₹"] == 1
    n2 = TextNormalizer(NormConfig(unknown_chars="drop_char"))
    assert n2("price ₹ ok") == "price ok"
    n3 = TextNormalizer(NormConfig(symbol_map={"₹": " rupees "}))
    assert n3("₹ 500") == "rupees 500"


def test_nukta_and_chandrabindu():
    assert TextNormalizer(NormConfig(nukta="strip"))("ज़रूर") == "जरूर"
    assert TextNormalizer(NormConfig(chandrabindu="to_anusvara"))("हँसी") == "हंसी"
    assert TextNormalizer()("ज़रूर") == "ज़रूर"


def test_empty_and_zero_width():
    n = TextNormalizer()
    assert n.normalize("।, !").reason == "empty"
    assert n("नमस्ते‍  दुनिया") == "नमस्ते दुनिया"


def test_script_profile():
    assert script_profile("जी सर digital") == "mixed"
    assert script_profile("जी सर") == "hi"
    assert script_profile("hello") == "en"
