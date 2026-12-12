import pytest
from pydantic import ValidationError
from main import (
    app,
    read_root,
    grade_endpoint,
    grade_batch_endpoint,
    pos_tag_endpoint,
    lemmatize_endpoint,
)
from schemas import (
    EssayRequest,
    BatchEssayRequest,
    PosTagRequest,
    LemmatizeRequest,
)


class _InProcessResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FastInProcessClient:
    """
    In-process test client untuk FastAPI yang mengeksekusi validasi Pydantic
    dan fungsi endpoint main.py secara langsung di memori tanpa membuat
    Windows loopback TCP socket (socket.socketpair pada anyio/ProactorEventLoop),
    sehingga eksekusi pytest jauh lebih cepat dan tidak pernah tertahan di sandbox.
    """

    def __init__(self, fastapi_app):
        self.app = fastapi_app

    def get(self, path: str) -> _InProcessResponse:
        if path == "/":
            return _InProcessResponse(200, read_root())
        return _InProcessResponse(404, {"detail": "Not Found"})

    def head(self, path: str) -> _InProcessResponse:
        if path == "/":
            read_root()
            return _InProcessResponse(200, None)
        return _InProcessResponse(404, None)

    def post(self, path: str, json: dict) -> _InProcessResponse:
        try:
            if path == "/grade":
                req = EssayRequest.model_validate(json)
                res = grade_endpoint(req)
                return _InProcessResponse(200, res.model_dump(mode="json"))
            if path == "/grade-batch":
                req = BatchEssayRequest.model_validate(json)
                res = grade_batch_endpoint(req)
                return _InProcessResponse(200, res.model_dump(mode="json"))
            if path == "/pos-tag":
                req = PosTagRequest.model_validate(json)
                res = pos_tag_endpoint(req)
                return _InProcessResponse(200, res.model_dump(mode="json"))
            if path == "/lemmatize":
                req = LemmatizeRequest.model_validate(json)
                res = lemmatize_endpoint(req)
                return _InProcessResponse(200, res.model_dump(mode="json"))
            return _InProcessResponse(404, {"detail": "Not Found"})
        except ValidationError as exc:
            return _InProcessResponse(422, {"detail": exc.errors()})


client = _FastInProcessClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to Hybrid Essay Grader API"}

    head_response = client.head("/")
    assert head_response.status_code == 200

# ---------------------------------------------------------------------------
# Test 1: Kasus dasar Bahasa Indonesia
# ---------------------------------------------------------------------------
def test_grade_basic_indonesian():
    payload = {
        "student_answer": "Fotosintesis adalah proses tumbuhan membuat makanan dengan bantuan sinar matahari",
        "reference_answers": [
            "Fotosintesis adalah proses di mana tumbuhan hijau membuat makanannya sendiri dari karbon dioksida dan air dengan menggunakan energi cahaya matahari."
        ],
        "keywords": [
            {"keyword": "tumbuhan", "weight": 1.0},
            {"keyword": "makanan", "weight": 1.5},
            {"keyword": "matahari", "weight": 2.0},
            {"keyword": "karbon dioksida", "weight": 2.0},
        ],
        "rule_weight": 0.4,
        "lsa_weight": 0.6,
    }
    response = client.post("/grade", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "final_score" in data
    assert "rule_based_score" in data
    assert "lsa_score" in data
    assert "matched_keywords" in data
    assert len(data["matched_keywords"]) > 0
    # Verifikasi fusion formula (toleransi 0.05 untuk floating-point rounding)
    expected = (data["rule_based_score"] * 0.4) + (data["lsa_score"] * 0.6)
    assert data["final_score"] == pytest.approx(expected, abs=0.05)


# ---------------------------------------------------------------------------
# Test 2: Multiple Reference Answers (bilingual)
# ---------------------------------------------------------------------------
def test_grade_multiple_reference_answers_bilingual():
    payload = {
        "student_answer": "Photosynthesis is the process where plants produce food using sunlight and carbon dioxide.",
        "reference_answers": [
            "Fotosintesis adalah proses tumbuhan hijau membuat makanan dari karbon dioksida dan air menggunakan energi cahaya matahari.",
            "Photosynthesis is the process by which green plants make their own food from carbon dioxide and water using sunlight energy.",
        ],
        "keywords": [
            {"keyword": "photosynthesis", "weight": 2.0},
            {"keyword": "plants", "weight": 1.0},
            {"keyword": "sunlight", "weight": 1.5},
            {"keyword": "carbon dioxide", "weight": 2.0},
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }
    response = client.post("/grade", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["final_score"] > 0
    assert data["lsa_score"] > 0


# ---------------------------------------------------------------------------
# Test 3: Penanganan Negasi via N-gram
# ---------------------------------------------------------------------------
def test_negation_lowers_lsa_score():
    base_payload = {
        "reference_answers": ["Suhu air naik ketika dipanaskan."],
        "keywords": [{"keyword": "suhu", "weight": 1.0}],
        "rule_weight": 0.0,
        "lsa_weight": 1.0,
    }

    correct = {**base_payload, "student_answer": "Suhu air naik saat dipanaskan."}
    negated = {**base_payload, "student_answer": "Suhu air tidak naik saat dipanaskan."}

    r_correct = client.post("/grade", json=correct)
    r_negated = client.post("/grade", json=negated)
    
    score_correct = r_correct.json()["lsa_score"]
    score_negated = r_negated.json()["lsa_score"]

    assert score_correct > score_negated, (
        f"Expected correct ({score_correct}) > negated ({score_negated})"
    )


# ---------------------------------------------------------------------------
# Test 4: Bobot dinamis keyword
# ---------------------------------------------------------------------------
def test_dynamic_keyword_weights():
    payload_low_weight = {
        "student_answer": "tumbuhan melakukan proses",
        "reference_answers": ["Fotosintesis adalah proses tumbuhan menghasilkan makanan."],
        "keywords": [
            {"keyword": "tumbuhan", "weight": 1.0},
            {"keyword": "makanan", "weight": 5.0},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    payload_high_weight = {
        "student_answer": "makanan dihasilkan dari proses ini",
        "reference_answers": ["Fotosintesis adalah proses tumbuhan menghasilkan makanan."],
        "keywords": [
            {"keyword": "tumbuhan", "weight": 1.0},
            {"keyword": "makanan", "weight": 5.0},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }

    r_low = client.post("/grade", json=payload_low_weight)
    r_high = client.post("/grade", json=payload_high_weight)

    assert r_high.json()["rule_based_score"] > r_low.json()["rule_based_score"]

# ---------------------------------------------------------------------------
# Test 5: Strict Keyword (Case Sensitive & Punctuation)
# ---------------------------------------------------------------------------
def test_strict_keyword_matching():
    payload = {
        "reference_answers": ["Ibu kota Indonesia adalah Jakarta."],
        "keywords": [
            {"keyword": "Jakarta", "weight": 1.0, "strict": True}, # Harus 'J' besar
            {"keyword": "ibu kota", "weight": 1.0, "strict": False} # Bebas
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    
    # 1. Jawaban benar (kapital sesuai)
    p_correct = {**payload, "student_answer": "Ibu kota kita adalah Jakarta."}
    r_correct = client.post("/grade", json=p_correct).json()
    assert "Jakarta (matched: Jakarta)" in r_correct["matched_keywords"]
    assert "ibu kota (matched: ibu kota)" in r_correct["matched_keywords"]
    assert r_correct["rule_based_score"] == 100.0
    
    # 2. Jawaban salah (huruf kecil)
    p_wrong_case = {**payload, "student_answer": "Ibu kota kita adalah jakarta."}
    r_wrong_case = client.post("/grade", json=p_wrong_case).json()
    assert "Jakarta (matched: Jakarta)" not in r_wrong_case["matched_keywords"] # Gagal match karena strict
    assert "ibu kota (matched: ibu kota)" in r_wrong_case["matched_keywords"] # Tetap match karena tidak strict
    assert r_wrong_case["rule_based_score"] == 50.0

# ---------------------------------------------------------------------------
# Test 6: Strict Keyword (Tanda Koma di Tengah)
# ---------------------------------------------------------------------------
def test_strict_keyword_punctuation():
    payload = {
        "reference_answers": ["di sungai, pasar, dan lingkungan permukiman"],
        "keywords": [
            {"keyword": "sungai, pasar, dan", "weight": 1.0, "strict": True}, 
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    
    # 1. Jawaban dengan koma yang benar
    p_correct = {**payload, "student_answer": "Mereka ada di sungai, pasar, dan lingkungan."}
    r_correct = client.post("/grade", json=p_correct).json()
    assert "sungai, pasar, dan (matched: sungai, pasar, dan)" in r_correct["matched_keywords"]
    assert r_correct["rule_based_score"] == 100.0
    
    # 2. Jawaban dengan koma yang salah (kurang koma sebelum 'dan')
    p_wrong = {**payload, "student_answer": "Mereka ada di sungai, pasar dan lingkungan."}
    r_wrong = client.post("/grade", json=p_wrong).json()
    assert "sungai, pasar, dan (matched: sungai, pasar, dan)" not in r_wrong["matched_keywords"]
    assert r_wrong["rule_based_score"] == 0.0

# ---------------------------------------------------------------------------
# Test 7: Keyword Alias (Synonym Groups with '/')
# ---------------------------------------------------------------------------
def test_keyword_alias_synonyms():
    payload = {
        "reference_answers": ["Siswa harus sadar akan kewajiban mereka."],
        "keywords": [
            {"keyword": "kewajiban / tanggung jawab / tugas", "weight": 2.0},
            {"keyword": "sadar", "weight": 1.0}
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }

    # 1. Menggunakan kata asli 'kewajiban'
    p1 = {**payload, "student_answer": "Mereka harus sadar akan kewajiban."}
    r1 = client.post("/grade", json=p1).json()
    assert r1["rule_based_score"] == 100.0
    assert "kewajiban / tanggung jawab / tugas (matched: kewajiban)" in r1["matched_keywords"]

    # 2. Menggunakan alias 'tanggung jawab'
    p2 = {**payload, "student_answer": "Mereka harus sadar akan tanggung jawab."}
    r2 = client.post("/grade", json=p2).json()
    assert r2["rule_based_score"] == 100.0
    assert "kewajiban / tanggung jawab / tugas (matched: tanggung jawab)" in r2["matched_keywords"]

    # 3. Menggunakan alias 'tugas' dan kehilangan kata 'sadar'
    p3 = {**payload, "student_answer": "Ini adalah tugas mereka."}
    r3 = client.post("/grade", json=p3).json()
    # Hanya match alias tugas (bobot 2.0), gagal sadar (bobot 1.0). Skor = (2/3)*100 = 66.66
    assert r3["rule_based_score"] == pytest.approx(66.66, abs=0.1)
    assert "kewajiban / tanggung jawab / tugas (matched: tugas)" in r3["matched_keywords"]

# ---------------------------------------------------------------------------
# Test 8: Math Evaluation with SymPy
# ---------------------------------------------------------------------------
def test_math_evaluation_sympy():
    payload = {
        "student_answer": "Diketahui bahwa rumus awal adalah Q = 10000 - 0.5P => maka dari itu",
        "reference_answers": ["Q = 10000 - 0.5P"],
        "keywords": [],
        "math_steps": [
            {"equation": "Q = 10000 - 0.5 * P", "weight": 1.0}
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }

    # 1. Exact mathematical match
    r1 = client.post("/grade", json=payload).json()
    assert r1["math_score"] == 100.0
    assert r1["final_score"] == 100.0

    # 2. Equivalent mathematical formulation (swapped sides, different coefficient style)
    p2 = {**payload, "student_answer": "Ternyata hasilnya 0.5P + Q = 10.000, benar kan?"}
    r2 = client.post("/grade", json=p2).json()
    assert r2["math_score"] == 100.0

    # 3. Incorrect math
    p3 = {**payload, "student_answer": "Q = 5000 - 0.5P"}
    r3 = client.post("/grade", json=p3).json()
    assert r3["math_score"] == 0.0


# ---------------------------------------------------------------------------
# Test 9: Required Keywords Count (Target Match Capping)
# ---------------------------------------------------------------------------
def test_required_keywords_count():
    # Ada 8 opsi kata kunci, tapi soal hanya meminta minimal 3 kata kunci untuk nilai 100%
    payload = {
        "student_answer": "Siswa menyebutkan apel, jeruk, dan mangga saja.",
        "reference_answers": ["Siswa menyebutkan buah-buahan lokal seperti apel, jeruk, mangga, pisang, pepaya, nanas, melon, semangka."],
        "keywords": [
            {"keyword": "apel", "weight": 1.0},
            {"keyword": "jeruk", "weight": 1.0},
            {"keyword": "mangga", "weight": 1.0},
            {"keyword": "pisang", "weight": 1.0},
            {"keyword": "pepaya", "weight": 1.0},
            {"keyword": "nanas", "weight": 1.0},
            {"keyword": "melon", "weight": 1.0},
            {"keyword": "semangka", "weight": 1.0},
        ],
        "required_keywords_count": 3,
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
        "tgate": 0.0
    }

    # 1. Siswa menjawab 3 dari 8 kata kunci -> berhak dapat nilai 100%
    r1 = client.post("/grade", json=payload).json()
    assert r1["rule_based_score"] == 100.0
    assert len(r1["matched_keywords"]) == 3

    # 2. Siswa menjawab 4 dari 8 kata kunci -> tetap 100% (capping)
    p2 = {**payload, "student_answer": "Siswa menyebutkan apel, jeruk, mangga, dan pisang."}
    r2 = client.post("/grade", json=p2).json()
    assert r2["rule_based_score"] == 100.0
    assert len(r2["matched_keywords"]) == 4

    # 3. Siswa hanya menjawab 2 dari target 3 -> skor = (2/3) * 100 = 66.67
    p3 = {**payload, "student_answer": "Hanya ada apel dan jeruk di sini."}
    r3 = client.post("/grade", json=p3).json()
    assert r3["rule_based_score"] == pytest.approx(66.67, abs=0.1)
    assert len(r3["matched_keywords"]) == 2


# ---------------------------------------------------------------------------
# Test 10: Normalisasi HTML, Enter (<p>), dan Shift + Enter (<br>) pada Math
# ---------------------------------------------------------------------------
def test_math_steps_with_html_enter_and_shift_enter():
    base_payload = {
        "reference_answers": ["Q = 10000 - 0.5P\nP = 20000 - 2Q"],
        "keywords": [],
        "math_steps": [
            {"equation": "Q = 10000 - 0.5 * P", "weight": 1.0},
            {"equation": "P = 20000 - 2 * Q", "weight": 1.0}
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }

    # 1. Siswa menggunakan Enter di Rich Text Editor (<p>...</p>)
    p_enter = {
        **base_payload,
        "student_answer": "<p>Langkah 1: Q = 10000 - 0.5P</p><p>Langkah 2: P = 20000 - 2Q</p>"
    }
    r_enter = client.post("/grade", json=p_enter).json()
    assert r_enter["math_score"] == 100.0, f"Expected 100.0 for Enter (<p>), got {r_enter['math_score']}"

    # 2. Siswa menggunakan Shift + Enter di Rich Text Editor (<br> / <br/>)
    p_shift_enter = {
        **base_payload,
        "student_answer": "Langkah 1: Q = 10000 - 0.5P<br>Langkah 2: P = 20000 - 2Q"
    }
    r_shift_enter = client.post("/grade", json=p_shift_enter).json()
    assert r_shift_enter["math_score"] == 100.0, f"Expected 100.0 for Shift+Enter (<br>), got {r_shift_enter['math_score']}"

    # 3. Siswa menggunakan Enter biasa pada Textarea (\r\n / \n)
    p_crlf = {
        **base_payload,
        "student_answer": "Langkah 1: Q = 10000 - 0.5P\r\nLangkah 2: P = 20000 - 2Q"
    }
    r_crlf = client.post("/grade", json=p_crlf).json()
    assert r_crlf["math_score"] == 100.0, f"Expected 100.0 for CRLF (\\r\\n), got {r_crlf['math_score']}"


# ---------------------------------------------------------------------------
# Test 11: Normalisasi HTML pada Jawaban Esai Deskriptif & Strict Keyword
# ---------------------------------------------------------------------------
def test_essay_with_rich_text_html_entities_and_strict():
    payload = {
        "student_answer": "<p>Ibu kota kita adalah <b>Jakarta</b>&nbsp;dan memiliki <i>sungai</i>.</p>",
        "reference_answers": ["<p>Ibu kota kita adalah <b>Jakarta</b>.</p>"],
        "keywords": [
            {"keyword": "Jakarta", "weight": 1.0, "strict": True},
            {"keyword": "sungai", "weight": 1.0, "strict": False}
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }
    r = client.post("/grade", json=payload).json()
    assert r["rule_based_score"] == 100.0
    assert "Jakarta (matched: Jakarta)" in r["matched_keywords"]
    assert r["lsa_score"] > 0


# ---------------------------------------------------------------------------
# Test 12: Unit Test Ekspansi Kontraksi Bahasa Inggris
# ---------------------------------------------------------------------------
def test_expand_contractions_unit():
    from nlp_pipeline.preprocessing import expand_contractions
    assert expand_contractions("don't") == "do not"
    assert expand_contractions("won't") == "will not"
    assert expand_contractions("can't") == "can not"
    assert expand_contractions("it's") == "it is"
    assert expand_contractions("they're") == "they are"
    # Curly apostrophe (’ dan ‘)
    assert expand_contractions("don’t") == "do not"
    assert expand_contractions("it’s") == "it is"
    # Tanpa apostrof
    assert expand_contractions("cant") == "can not"
    assert expand_contractions("wont") == "will not"


# ---------------------------------------------------------------------------
# Test 13: Integrasi Kontraksi pada Evaluasi Esai Bahasa Inggris (Rule-Based & LSA)
# ---------------------------------------------------------------------------
def test_grade_english_contractions_and_negation_symmetry():
    # Kunci memakai "does not", siswa memakai "doesn't" dan kutip keriting "doesn’t"
    payload = {
        "reference_answers": ["The water temperature does not increase when boiling."],
        "keywords": [
            {"keyword": "not increase / does not increase", "weight": 2.0},
            {"keyword": "temperature", "weight": 1.0}
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }

    # 1. Siswa menjawab memakai kontraksi standar ("doesn't")
    p1 = {**payload, "student_answer": "The water temperature doesn't increase when boiling."}
    r1 = client.post("/grade", json=p1).json()
    assert r1["rule_based_score"] == 100.0
    assert r1["lsa_score"] > 80.0  # Kemiripan tinggi dan tidak terkena penalti asimetri negasi

    # 2. Siswa menjawab memakai curly apostrophe ("doesn’t")
    p2 = {**payload, "student_answer": "The water temperature doesn’t increase when boiling."}
    r2 = client.post("/grade", json=p2).json()
    assert r2["rule_based_score"] == 100.0
    assert r2["lsa_score"] > 80.0


# ---------------------------------------------------------------------------
# Test 14: Unit Test Konversi Angka ke Kata Selektif (Num2Words)
# ---------------------------------------------------------------------------
def test_convert_numbers_to_words_unit():
    from nlp_pipeline.preprocessing import convert_numbers_to_words
    # Bahasa Indonesia
    assert "lima sila" in convert_numbers_to_words("Pancasila memiliki 5 sila dan 3 pilar.")
    assert "tiga pilar" in convert_numbers_to_words("Pancasila memiliki 5 sila dan 3 pilar.")
    # Bahasa Inggris otomatis
    assert "three main factors" in convert_numbers_to_words("There are 3 main factors and 10 principles.")
    assert "ten principles" in convert_numbers_to_words("There are 3 main factors and 10 principles.")
    # Selektif: mengabaikan baris persamaan matematika dengan tanda '='
    math_line = "Persamaan: 2x + 4 = 10"
    assert convert_numbers_to_words(math_line) == math_line
    # Selektif: desimal dan angka tahun tidak diubah menjadi kata panjang
    assert "4.0" in convert_numbers_to_words("Era Revolusi Industri 4.0 terjadi tahun 2024.")
    assert "2024" in convert_numbers_to_words("Era Revolusi Industri 4.0 terjadi tahun 2024.")


# ---------------------------------------------------------------------------
# Test 15: Integrasi Num2Words pada Evaluasi Esai (Angka vs Huruf)
# ---------------------------------------------------------------------------
def test_grade_essay_with_num2words_matching():
    # Kunci memakai kata "lima sila", siswa menulis angka "5 sila"
    payload = {
        "student_answer": "Negara Indonesia berlandaskan 5 sila dan 3 pilar utama.",
        "reference_answers": ["Negara Indonesia berlandaskan lima sila dan tiga pilar utama."],
        "keywords": [
            {"keyword": "lima sila", "weight": 2.0},
            {"keyword": "tiga pilar", "weight": 1.0}
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }
    r = client.post("/grade", json=payload).json()
    # Siswa tetap dapat nilai sempurna meskipun menulis "5" bukan "lima"
    assert r["rule_based_score"] == 100.0
    assert r["lsa_score"] > 85.0
    assert "lima sila (matched: lima sila)" in r["matched_keywords"]
    assert "tiga pilar (matched: tiga pilar)" in r["matched_keywords"]


# ---------------------------------------------------------------------------
# Test 16: Opsi Menonaktifkan Num2Words (convert_numbers=False)
# ---------------------------------------------------------------------------
def test_grade_essay_disable_num2words():
    # Jika convert_numbers dinonaktifkan, "5 sila" tidak akan dikonversi ke "lima sila"
    payload = {
        "student_answer": "Negara Indonesia berlandaskan 5 sila.",
        "reference_answers": ["Negara Indonesia berlandaskan lima sila."],
        "keywords": [
            {"keyword": "lima sila", "weight": 2.0}
        ],
        "convert_numbers": False,
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    r = client.post("/grade", json=payload).json()
    # Angka 5 dihapus oleh regex pembersih angka biasa tanpa konversi, sehingga gagal match
    assert r["rule_based_score"] == 0.0


# ---------------------------------------------------------------------------
# Test 17: Preservasi Angka Tahun 4-Digit (Sejarah / Faktual)
# ---------------------------------------------------------------------------
def test_preserve_historical_years():
    base_payload = {
        "reference_answers": ["Proklamasi kemerdekaan Indonesia dibacakan pada 17 Agustus 1945."],
        "keywords": [
            {"keyword": "1945", "weight": 2.0},
            {"keyword": "agustus", "weight": 1.0}
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }

    # 1. Siswa menjawab dengan tahun yang benar ("1945")
    p_correct = {**base_payload, "student_answer": "Indonesia merdeka pada 17 Agustus 1945."}
    r_correct = client.post("/grade", json=p_correct).json()
    assert r_correct["rule_based_score"] == 100.0
    assert "1945 (matched: 1945)" in r_correct["matched_keywords"]
    assert r_correct["lsa_score"] > 50.0

    # 2. Siswa menjawab dengan tahun yang salah ("1948")
    p_wrong = {**base_payload, "student_answer": "Indonesia merdeka pada 17 Agustus 1948."}
    r_wrong = client.post("/grade", json=p_wrong).json()
    # Keyword '1945' (bobot 2.0) gagal cocok, hanya 'agustus' (bobot 1.0) yang cocok -> skor (1/3)*100 = 33.33
    assert r_wrong["rule_based_score"] == pytest.approx(33.33, abs=0.1)
    assert "1945 (matched: 1945)" not in r_wrong["matched_keywords"]
    assert "agustus (matched: agustus)" in r_wrong["matched_keywords"]
    # Siswa dengan tahun benar mendapat skor LSA lebih tinggi daripada siswa yang salah tahun
    assert r_correct["lsa_score"] > r_wrong["lsa_score"]


# ---------------------------------------------------------------------------
# Test 18: Lemmatisasi Bilingual (Bahasa Indonesia & Bahasa Inggris)
# ---------------------------------------------------------------------------
def test_bilingual_lemmatization():
    from nlp_pipeline.preprocessing import _normalize_word, lemmatize_text

    # 1. Lemmatisasi Bahasa Indonesia (menggunakan nlp-id)
    assert _normalize_word("menuliskan") == "tulis"
    assert _normalize_word("tumbuhan") == "tumbuh"
    assert _normalize_word("makanan") == "makan"
    assert _normalize_word("kewajiban") == "wajib"
    assert _normalize_word("mengembangkan") == "kembang"

    # 2. Lemmatisasi Bahasa Inggris (menggunakan spaCy en_core_web_sm)
    assert _normalize_word("running") == "run"
    assert _normalize_word("producing") == "produce"
    assert _normalize_word("plants") == "plant"
    assert _normalize_word("children") == "child"
    assert _normalize_word("books") == "book"

    # 3. Kata yang HARUS dipertahankan (negasi, bilangan, angka tahun)
    assert _normalize_word("tidak") == "tidak"
    assert _normalize_word("bukan") == "bukan"
    assert _normalize_word("not") == "not"
    assert _normalize_word("lima") == "lima"
    assert _normalize_word("five") == "five"
    assert _normalize_word("1945") == "1945"
    assert _normalize_word("2024") == "2024"

    # 4. Lemmatisasi kalimat utuh (Code-switching / Campuran)
    mixed_sentence = "Siswa sedang running algoritma machine learning di laptop"
    lemmatized = lemmatize_text(mixed_sentence)
    # Memastikan kata bahasa inggris "running" tereduksi jadi "run", dan kata ID tereduksi
    assert "run" in lemmatized
    assert "laptop" in lemmatized


# ---------------------------------------------------------------------------
# Test 19: Part-of-Speech (POS) Tagging Bilingual
# ---------------------------------------------------------------------------
def test_bilingual_pos_tagging():
    from nlp_pipeline.preprocessing import get_pos_tags

    # 1. POS Tagging Bahasa Indonesia
    id_text = "Tumbuhan hijau membuat makanannya sendiri."
    id_tags = get_pos_tags(id_text)
    assert len(id_tags) > 0
    tokens_dict = dict(id_tags)
    assert tokens_dict.get("Tumbuhan") == "NN"
    assert tokens_dict.get("hijau") == "JJ"
    assert tokens_dict.get("membuat") == "VB"

    # 2. POS Tagging Bahasa Inggris
    en_text = "Green plants produce food using sunlight."
    en_tags = get_pos_tags(en_text)
    assert len(en_tags) > 0
    en_tokens_dict = dict(en_tags)
    assert en_tokens_dict.get("plants") == "NOUN"
    assert en_tokens_dict.get("produce") == "VERB"
    assert en_tokens_dict.get("food") == "NOUN"

    # 3. POS Tagging Campuran (Code-Switching)
    mixed_text = "Siswa sedang running machine learning di laptop."
    mixed_tags = get_pos_tags(mixed_text, refine_foreign=False)
    # Kata bahasa inggris dalam kalimat Indonesia diberi tag 'FW' (Foreign Word)
    fw_tokens = [tok for tok, tag in mixed_tags if tag == "FW"]
    assert "running" in fw_tokens or "machine" in fw_tokens

    # 4. Refined Foreign Words (refine_foreign=True)
    refined_tags = get_pos_tags(mixed_text, refine_foreign=True)
    tag_lookup = dict(refined_tags)
    assert "FW (VERB)" in tag_lookup.get("running", "")


# ---------------------------------------------------------------------------
# Test 20: Endpoint API /pos-tag dan /lemmatize
# ---------------------------------------------------------------------------
def test_api_pos_tag_and_lemmatize_endpoints():
    # 1. Endpoint /pos-tag (Bahasa Indonesia)
    resp_pos = client.post("/pos-tag", json={
        "text": "Tumbuhan melakukan fotosintesis.",
        "refine_foreign": False
    })
    assert resp_pos.status_code == 200
    data_pos = resp_pos.json()
    assert "tags" in data_pos
    assert len(data_pos["tags"]) > 0
    tag_map = {item["token"]: item["tag"] for item in data_pos["tags"]}
    assert tag_map.get("Tumbuhan") == "NN"

    # 2. Endpoint /pos-tag dengan refine_foreign (Campuran)
    resp_mixed = client.post("/pos-tag", json={
        "text": "Mereka sedang running testing otomatis.",
        "refine_foreign": True
    })
    assert resp_mixed.status_code == 200
    mixed_tag_map = {item["token"]: item["tag"] for item in resp_mixed.json()["tags"]}
    assert "FW (VERB)" in mixed_tag_map.get("running", "")

    # 3. Endpoint /lemmatize
    resp_lem = client.post("/lemmatize", json={
        "text": "Siswa menuliskan jawaban sambil running program."
    })
    assert resp_lem.status_code == 200
    data_lem = resp_lem.json()
    assert "lemmatized_text" in data_lem
    # 'menuliskan' -> 'tulis', 'running' -> 'run'
    assert "tulis" in data_lem["lemmatized_text"]
    assert "run" in data_lem["lemmatized_text"]


# ---------------------------------------------------------------------------
# Test 21: Integrasi Koreksi Esai dengan Lemmatisasi Morfologi Fleksibel
# ---------------------------------------------------------------------------
def test_grade_essay_with_bilingual_lemmatization():
    # Kunci jawaban menggunakan bentuk dasar/infleksi berbeda
    payload = {
        "student_answer": "Green plants are producing foods by absorbing sunlight and carbon dioxide.",
        "reference_answers": [
            "Plants produce food by absorbing sunlight and carbon dioxide."
        ],
        "keywords": [
            {"keyword": "produce food", "weight": 2.0},
            {"keyword": "sunlight", "weight": 1.5},
            {"keyword": "carbon dioxide", "weight": 2.0}
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }
    r = client.post("/grade", json=payload).json()
    # 'producing foods' di-lemmatize menjadi 'produce food' sehingga keyword match 100%
    assert r["rule_based_score"] == 100.0
    assert r["lsa_score"] > 85.0
    assert "produce food (matched: produce food)" in r["matched_keywords"]


# ---------------------------------------------------------------------------
# Test 22: Feature Flags Preprocessing (Unit Test)
# ---------------------------------------------------------------------------
def test_preprocessing_feature_flags_unit():
    from nlp_pipeline.preprocessing import preprocess_text

    text = "<p>Green Plants are <b>producing</b> 5 foods in 1945, don't stop!</p>"

    # 1. Default (Semua flags aktif)
    default_out = preprocess_text(text)
    assert "<p>" not in default_out
    assert "five" in default_out  # num2words aktif
    assert "1945" in default_out  # tahun dipreservasi
    assert "produce" in default_out  # lemmatisasi aktif
    assert "dont" not in default_out and "not" in default_out  # kontraksi diekspansi

    # 2. Matikan Lemmatisasi (use_lemmatization=False)
    no_lem_out = preprocess_text(text, use_lemmatization=False)
    assert "producing" in no_lem_out  # tetap 'producing', tidak di-lemmatize jadi 'produce'

    # 3. Matikan Stopword Removal (remove_stopwords=False)
    no_stop_out = preprocess_text(text, remove_stopwords=False)
    # Stopword bahasa Inggris seperti 'in' atau 'are' tetap ada di output
    assert "in" in no_stop_out.split() or "are" in no_stop_out.split()

    # 4. Matikan Preservasi Tahun (preserve_years=False)
    no_year_out = preprocess_text(text, preserve_years=False)
    assert "1945" not in no_year_out

    # 5. Matikan Case Folding (case_folding=False)
    no_case_out = preprocess_text("Tumbuhan Hijau", case_folding=False, use_lemmatization=False)
    assert "Tumbuhan" in no_case_out and "Hijau" in no_case_out


# ---------------------------------------------------------------------------
# Test 23: Feature Flags On/Off pada API Grading
# ---------------------------------------------------------------------------
def test_preprocessing_flags_in_api_grading():
    payload_base = {
        "student_answer": "Tumbuhan melakukan proses fotosintesis.",
        "reference_answers": ["Tumbuhan melakukan proses fotosintesis."],
        "keywords": [{"keyword": "tumbuh", "weight": 1.0}],  # Kunci dalam bentuk kata dasar
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }

    # Kasus A: Lemmatisasi AKTIF (default)
    # Siswa menulis 'tumbuhan' -> di-lemmatize jadi 'tumbuh' -> cocok dengan keyword 'tumbuh'
    res_with_lem = client.post("/grade", json={**payload_base, "use_lemmatization": True}).json()
    assert res_with_lem["rule_based_score"] == 100.0

    # Kasus B: Lemmatisasi DINONAKTIFKAN (use_lemmatization=False)
    # Siswa menulis 'tumbuhan' -> tetap 'tumbuhan' -> tidak cocok dengan keyword 'tumbuh'
    res_without_lem = client.post("/grade", json={**payload_base, "use_lemmatization": False}).json()
    assert res_without_lem["rule_based_score"] == 0.0

    # Kasus C: Mengirim konfigurasi via objek nested preprocessing_flags
    res_nested = client.post("/grade", json={
        **payload_base,
        "preprocessing_flags": {
            "use_lemmatization": False
        }
    }).json()
    assert res_nested["rule_based_score"] == 0.0


# ---------------------------------------------------------------------------
# Test 24: Ekspansi Sinonim Otomatis pada Rule-Based (ID & EN + Toggle Flag)
# ---------------------------------------------------------------------------
def test_synonym_expansion_rule_based():
    # Guru hanya menulis keyword tunggal "mencemari" dan "konsumtif" tanpa garis miring '/'
    # Siswa menulis sinonimnya: "mengotori" dan "boros"
    payload = {
        "student_answer": "Limbah pabrik mengotori sungai dan perilaku boros merugikan masyarakat.",
        "reference_answers": [
            "Limbah pabrik mencemari sungai dan perilaku konsumtif merugikan masyarakat."
        ],
        "keywords": [
            {"keyword": "mencemari", "weight": 2.0},
            {"keyword": "konsumtif", "weight": 2.0},
        ],
        "rule_weight": 0.7,
        "lsa_weight": 0.3,
    }

    # 1. Default (use_synonyms=False / Rule-Based Murni): tidak mencocokkan sinonim yang tidak ditulis eksplisit
    res_syn_default = client.post("/grade", json=payload).json()
    assert res_syn_default["rule_based_score"] == 0.0
    assert len(res_syn_default["matched_keywords"]) == 0

    # 2. Jika use_synonyms=True: kedua keyword harus cocok via ekspansi sinonim otomatis
    res_syn_on = client.post("/grade", json={**payload, "use_synonyms": True}).json()
    assert res_syn_on["rule_based_score"] == 100.0
    assert len(res_syn_on["matched_keywords"]) == 2

    # 3. Jika use_synonyms=False eksplisit: tetap 0.0
    res_syn_off = client.post("/grade", json={**payload, "use_synonyms": False}).json()
    assert res_syn_off["rule_based_score"] == 0.0
    assert len(res_syn_off["matched_keywords"]) == 0


# ---------------------------------------------------------------------------
# Test 25: Keamanan Strict Mode (**) dan Polysemy Guard pada Ekspansi Sinonim
# ---------------------------------------------------------------------------
def test_synonym_expansion_strict_and_polysemy_guard():
    # Keyword strict=True TIDAK BOLEH diekspansi ke sinonim meskipun use_synonyms=True
    payload_strict = {
        "student_answer": "Gaya hidup boros harus dihindari.",
        "reference_answers": ["Gaya hidup konsumtif harus dihindari."],
        "keywords": [
            {"keyword": "konsumtif", "weight": 1.0, "strict": True},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
        "use_synonyms": True,
    }
    res_strict = client.post("/grade", json=payload_strict).json()
    assert res_strict["rule_based_score"] == 0.0

    # Kata ambigu/polisemi seperti "bunga" atau "bisa" tidak boleh diekspansi sembarangan
    from nlp_pipeline.synonym_expander import get_synonyms
    assert len(get_synonyms("bisa")) == 0
    assert len(get_synonyms("bunga")) == 0


# ---------------------------------------------------------------------------
# Test 26: Penyelarasan Token Kanonik (Canonical Token Alignment) pada LSA
# ---------------------------------------------------------------------------
def test_lsa_canonical_token_alignment():
    # Siswa menggunakan kosakata sinonim penuh dari referensi guru
    payload = {
        "student_answer": "Binatang dan tanaman di rimba wajib dilindungi agar ekosistem tetap lestari.",
        "reference_answers": [
            "Hewan dan tumbuhan di hutan harus dijaga agar lingkungan tetap lestari."
        ],
        "keywords": [],
        "rule_weight": 0.0,
        "lsa_weight": 1.0,
    }

    res_aligned = client.post("/grade", json={**payload, "use_synonyms": True}).json()
    res_unaligned = client.post("/grade", json={**payload, "use_synonyms": False}).json()

    # Dengan Canonical Token Alignment, skor LSA harus jauh lebih tinggi dibanding tanpa alignment
    assert res_aligned["lsa_score"] > res_unaligned["lsa_score"]
    assert res_aligned["lsa_score"] >= 70.0


# ---------------------------------------------------------------------------
# Test 27: Keamanan Penalti Negasi pada LSA Canonical Token Alignment
# ---------------------------------------------------------------------------
def test_lsa_synonym_alignment_preserves_negation_penalty():
    ref = ["Sampah plastik mencemari lingkungan laut dan merusak ekosistem."]

    # Siswa A: positif menggunakan sinonim ("mengotori", "menghancurkan")
    res_pos = client.post("/grade", json={
        "student_answer": "Limbah plastik mengotori alam bahari dan menghancurkan ekosistem.",
        "reference_answers": ref,
        "keywords": [],
        "rule_weight": 0.0,
        "lsa_weight": 1.0,
        "use_synonyms": True,
    }).json()

    # Siswa B: kalimat negasi menggunakan sinonim ("tidak mengotori", "tidak menghancurkan")
    res_neg = client.post("/grade", json={
        "student_answer": "Limbah plastik tidak mengotori alam bahari dan tidak menghancurkan ekosistem.",
        "reference_answers": ref,
        "keywords": [],
        "rule_weight": 0.0,
        "lsa_weight": 1.0,
        "use_synonyms": True,
    }).json()

    # Skor kalimat bernegasi harus tetap dipotong oleh negation penalty
    assert res_neg["lsa_score"] < res_pos["lsa_score"]


# ---------------------------------------------------------------------------
# Test 28: Pelindung Kata Dasar Bahasa Indonesia Berakhiran '-s' (Language-Aware)
# ---------------------------------------------------------------------------
def test_language_aware_lemmatization_preserves_id_root_words():
    from nlp_pipeline.preprocessing import preprocess_text, _normalize_word

    # Kata dasar Bahasa Indonesia berakhiran '-s' tidak boleh dipotong oleh spaCy EN
    for word in ["boros", "kardus", "pedas", "gelas", "panas"]:
        assert _normalize_word(word) == word
        assert preprocess_text(word) == word

    # Dalam kalimat Bahasa Indonesia penuh
    assert "boros" in preprocess_text("Perilaku boros dan membeli kardus itu sangat merugikan.").split()
    # Dalam kalimat campuran (code-mixing), kata EN tetap terlemmatize
    assert "run" in preprocess_text("Siswa sedang running aplikasi baru.").split()


# ---------------------------------------------------------------------------
# Test 29: Perbaikan Strict Mode (Boundary Tanda Baca Ujung & HTML/Kutip Lengkung)
# ---------------------------------------------------------------------------
def test_strict_punctuation_boundaries_and_html_quotes():
    # 1. Kendala 1: Tanda baca di akhir/awal varian harus tetap menjaga batas kata di sisi satunya
    payload_boundary = {
        "reference_answers": ["Ada sungai, dan, hutan."],
        "keywords": [
            {"keyword": "dan,", "weight": 1.0, "strict": True},
            {"keyword": '"Halo', "weight": 1.0, "strict": True},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    # "badan," dan '"Halogen' TIDAK BOLEH false positive!
    r_false = client.post("/grade", json={
        **payload_boundary,
        "student_answer": 'Dia berkata "Halogen tidak bagus untuk badan, ya.'
    }).json()
    assert r_false["rule_based_score"] == 0.0

    # Jawaban presisi harus cocok keduanya
    r_true = client.post("/grade", json={
        **payload_boundary,
        "student_answer": 'Dia berkata "Halo di sungai, dan, hutan.'
    }).json()
    assert r_true["rule_based_score"] == 100.0

    # 2. Kendala 2: HTML tag terputus & kutip tipografi lengkung (“ ”) harus tetap cocok
    payload_html_quote = {
        "reference_answers": ['Ibu kota adalah Jakarta, katanya "Halo,"'],
        "keywords": [
            {"keyword": "Jakarta,", "weight": 1.0, "strict": True},
            {"keyword": '"Halo,"', "weight": 1.0, "strict": True},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    r_html_quote = client.post("/grade", json={
        **payload_html_quote,
        "student_answer": "<p>Ibu kota adalah <b>Jakarta</b>, katanya “Halo,” pelan.</p>"
    }).json()
    assert r_html_quote["rule_based_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 30: Strict Per-Varian ('**' hanya mengikat 1 varian di kanannya di dalam '/')
# ---------------------------------------------------------------------------
def test_strict_per_variant_slash_isolation():
    from evaluate_model import parse_keywords

    # Pilar campuran: **Jakarta strict, tetapi "ibukota" di pilar yang sama tetap non-strict
    parsed = parse_keywords("**Jakarta / ibukota : 2.0; **Pancasila / dasar negara : 1.0")
    assert len(parsed) == 2
    assert parsed[0].strict is False  # Per-varian ditangani oleh rule_based.py

    # 1. Siswa menulis "jakarta" (huruf kecil) dan "dasar negara" (huruf kecil) ->
    #    **Jakarta GAGAL, ibukota tidak ada; **Pancasila gagal, tetapi "dasar negara" (non-strict) COCOK!
    res_partial = client.post("/grade", json={
        "student_answer": "Ibu kota negara itu jakarta dengan dasar negara yang kuat.",
        "reference_answers": ["Ibu kota negara adalah Jakarta dengan Pancasila sebagai dasar negara."],
        "keywords": [k.model_dump() for k in parsed],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }).json()
    assert res_partial["rule_based_score"] == 33.33  # hanya bobot 1.0 dari total 3.0

    # 2. Siswa menulis "IBUKOTA" (non-strict di pilar yang diawali **Jakarta!) dan "Pancasila" -> Keduanya COCOK!
    res_full = client.post("/grade", json={
        "student_answer": "IBUKOTA negara itu menggunakan Pancasila.",
        "reference_answers": ["Ibu kota negara adalah Jakarta dengan Pancasila."],
        "keywords": [k.model_dump() for k in parsed],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }).json()
    assert res_full["rule_based_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 31: Proteksi Stopword pada Kata Kunci Non-Strict & Kurasi SEMANTIC_GUARD_WORDS
# ---------------------------------------------------------------------------
def test_non_strict_keyword_stopword_protection():
    # 1. "deskripsi umum" tanpa '**' tidak boleh terpotong jadi "deskripsi" saja
    payload_umum = {
        "reference_answers": ["Paragraf pertama berisi deskripsi umum."],
        "keywords": [
            {"keyword": "deskripsi umum", "weight": 1.0, "strict": False},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    # Siswa menulis berbagai variasi kapitalisasi -> harus selalu COCOK
    for variant_ans in ["DESKRIPSI UMUM", "Deskripsi Umum", "deskripsi umum", "DeSkRiPsI uMuM"]:
        res_ok = client.post("/grade", json={**payload_umum, "student_answer": variant_ans}).json()
        assert res_ok["rule_based_score"] == 100.0, f"Gagal pada variasi: {variant_ans}"

    # Siswa menulis "deskripsi bagian" -> TIDAK BOLEH cocok dengan "deskripsi umum"!
    res_diff = client.post("/grade", json={
        **payload_umum,
        "student_answer": "Paragraf kedua berisi deskripsi bagian."
    }).json()
    assert res_diff["rule_based_score"] == 0.0

    # 2. Frasa kunci yang mengandung stopword murni ("di atas") tetap terlindungi
    payload_prep = {
        "reference_answers": ["Buku berada di atas meja."],
        "keywords": [
            {"keyword": "di atas", "weight": 1.0, "strict": False},
        ],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
    }
    res_prep_ok = client.post("/grade", json={
        **payload_prep,
        "student_answer": "Buku itu terletak DI ATAS meja."
    }).json()
    assert res_prep_ok["rule_based_score"] == 100.0

    res_prep_fail = client.post("/grade", json={
        **payload_prep,
        "student_answer": "Buku itu terletak di bawah meja."
    }).json()
    assert res_prep_fail["rule_based_score"] == 0.0


# ---------------------------------------------------------------------------
# Test 32: Pra-Ekstraksi Koordinat Matematis (Q, P) dan (P, Q) pada SymPy
# ---------------------------------------------------------------------------
def test_math_coordinate_pairs_and_reversed_order():
    base_3c = {
        "reference_answers": ["Eq (Q:P): Eq (15:30000)"],
        "keywords": [],
        "math_steps": [
            {"equation": "P = 30000", "weight": 2.5},
            {"equation": "Q = 15", "weight": 2.5},
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }

    # 1. Kasus Elsinta: `eq (15 ; 30.000)` -> konvensi (Q, P)
    r_elsinta = client.post("/grade", json={**base_3c, "student_answer": "eq (15 ; 30.000)"}).json()
    assert r_elsinta["math_score"] == 100.0

    # 2. Koordinat standalone tanpa awalan `eq`: `(15, 30.000)`
    r_standalone = client.post("/grade", json={**base_3c, "student_answer": "(15, 30.000)"}).json()
    assert r_standalone["math_score"] == 100.0

    # 3. Kasus Achmad dengan label sumbu eksplisit `(P, Q) = (30.000, 15)`
    r_pq_labeled = client.post("/grade", json={
        **base_3c,
        "student_answer": "c. (P, Q) = (30.000, 15)"
    }).json()
    assert r_pq_labeled["math_score"] == 100.0

    # 4. Kasus Nadira tanpa label `(P, Q)`: `(c) Eq (30.000 ; 15)` -> terbalik, tidak boleh lolos
    r_reversed = client.post("/grade", json={
        **base_3c,
        "student_answer": "(c) Eq (30.000 ; 15)"
    }).json()
    assert r_reversed["math_score"] == 0.0

    # 5. Kasus desimal koma Indonesia Soal 4a: `Titik Keseimbangan E (7,5 ; 4,5)`
    r_4a = client.post("/grade", json={
        "student_answer": "Titik Keseimbangan E (7,5 ; 4,5)",
        "reference_answers": ["Titik keseimbangan : E = (Q=7,5 ; P=4,5)"],
        "keywords": [],
        "math_steps": [
            {"equation": "Q = 7.5", "weight": 5.0},
            {"equation": "P = 4.5", "weight": 5.0},
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }).json()
    assert r_4a["math_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 33: Ekstraksi Frasa Verbal Code-Switching & Auto-Discovery Label Variabel
# ---------------------------------------------------------------------------
def test_math_verbal_codeswitching_and_dynamic_labels():
    base_3c = {
        "reference_answers": ["P = 30000, Q = 15"],
        "keywords": [],
        "math_steps": [
            {"equation": "P = 30000", "weight": 2.5},
            {"equation": "Q = 15", "weight": 2.5},
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }

    # 1. Kasus Khalefa: `c) equilibrium is at the price Rp. 30.000 with quantity of 15.`
    r_khalefa = client.post("/grade", json={
        **base_3c,
        "student_answer": "c) equilibrium is at the price Rp. 30.000 with quantity of 15."
    }).json()
    assert r_khalefa["math_score"] == 100.0

    # 2. Frasa verbal Bahasa Indonesia + unit
    r_id_verbal = client.post("/grade", json={
        **base_3c,
        "student_answer": "Jadi harga sebesar Rp 30.000 dengan kuantitas 15 unit."
    }).json()
    assert r_id_verbal["math_score"] == 100.0

    # 3. Auto-discovery lintas mata pelajaran (Fisika: v & t dari kunci jawaban guru)
    r_physics = client.post("/grade", json={
        "student_answer": "Hasil perhitungannya adalah kelajuan 20 dengan durasi 5.",
        "reference_answers": ["Diketahui Kelajuan (v) adalah 20 dan Durasi (t) adalah 5."],
        "keywords": [],
        "math_steps": [
            {"equation": "v = 20", "weight": 1.0},
            {"equation": "t = 5", "weight": 1.0},
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }).json()
    assert r_physics["math_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 34: Persamaan Berantai (=), Mata Uang Rp, dan Alias Pe/Qe pada SymPy
# ---------------------------------------------------------------------------
def test_math_currency_chained_eq_and_equilibrium_aliases():
    base_3c = {
        "reference_answers": ["P = 30000, Q = 15"],
        "keywords": [],
        "math_steps": [
            {"equation": "P = 30000", "weight": 2.5},
            {"equation": "Q = 15", "weight": 2.5},
        ],
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
        "math_weight": 1.0,
    }

    # 1. Dua penugasan variabel dalam satu baris + alias Pe/Qe (Kasus Desta)
    r_desta = client.post("/grade", json={
        **base_3c,
        "student_answer": "c) Pe = 30.000 with the Qe = 15"
    }).json()
    assert r_desta["math_score"] == 100.0

    # 2. Satuan Rp sebelum angka + persamaan berantai `Q = -60.000 / -4.000 = 15`
    r_chained = client.post("/grade", json={
        **base_3c,
        "student_answer": "c. P = Rp 30.000\nQ = -60.000 / -4.000 = 15"
    }).json()
    assert r_chained["math_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 35: Isolasi Garis Miring ('/') & Auto Switch Flag remove_punctuation=False
# ---------------------------------------------------------------------------
def test_math_slash_isolation_and_auto_punctuation_switch():
    from schemas import EssayRequest
    from evaluate_model import parse_math_steps, parse_keywords

    # 1. Parser memisahkan math_steps vs keywords tanpa merusak pembagian '/'
    steps = parse_math_steps("(P - 12000)/4000 = (Q - 4000)/-2000 : 2; Qd = 10000 - 0.5*P : 18")
    assert len(steps) == 2
    assert steps[0].equation == "(P - 12000)/4000 = (Q - 4000)/-2000"
    assert steps[0].weight == 2.0

    kws = parse_keywords("kewajiban / tanggung jawab : 2.0")
    assert len(kws) == 1 and kws[0].keyword == "kewajiban / tanggung jawab"

    # 2. Auto switch flag remove_punctuation=False pada soal berkategori hitungan
    math_req = EssayRequest(
        student_answer="(P - 12.000)/4.000 = (Q - 4.000)/-2.000\nQd = 10.000 - 0,5P",
        reference_answers=["(P - 12000)/4000 = (Q - 4000)/-2000"],
        math_steps=steps,
        math_weight=1.0,
        rule_weight=0.0,
        lsa_weight=0.0,
    )
    assert math_req.get_preprocessing_flags().remove_punctuation is False

    # Tetapi jika eksplisit di-override user ke True, tetap dihormati
    math_req_override = EssayRequest(
        student_answer="Qd = 10000 - 0.5P",
        reference_answers=["Qd = 10000 - 0.5P"],
        math_steps=steps,
        math_weight=1.0,
        rule_weight=0.0,
        lsa_weight=0.0,
        remove_punctuation=True,
    )
    assert math_req_override.get_preprocessing_flags().remove_punctuation is True

    # Evaluasi API penuh dengan pembagian '/' menghasilkan math_score = 100.0
    res_api = client.post("/grade", json={
        "student_answer": "(P - 12.000)/4.000 = (Q - 4.000)/-2.000\nQd = 10.000 - 0,5P",
        "reference_answers": ["(P - 12000)/4000 = (Q - 4000)/-2000"],
        "math_steps": [s.model_dump() for s in steps],
        "math_weight": 1.0,
        "rule_weight": 0.0,
        "lsa_weight": 0.0,
    }).json()
    assert res_api["math_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 36: Auto-Trigger Mode (linguistic, exact, conceptual) dari Subject CBT
# ---------------------------------------------------------------------------
def test_subject_and_essay_mode_auto_triggers():
    from schemas import EssayRequest, MathStepItem

    # 1. Trigger Linguistic dari format dropdown CBT ("Bahasa Indonesia (XI)", "Bahasa Inggris (X)")
    req_bindo = EssayRequest(
        subject="Bahasa Indonesia (XI)",
        student_answer="Tumbuhan melakukan fotosintesis",
        reference_answers=["Tumbuhan melakukan fotosintesis"],
    )
    assert req_bindo.resolve_essay_mode() == "linguistic"
    flags_bindo = req_bindo.get_preprocessing_flags()
    assert flags_bindo.use_lemmatization is True
    assert flags_bindo.use_synonyms is False
    assert flags_bindo.convert_numbers is True
    assert flags_bindo.remove_punctuation is True

    # 2. Trigger Exact dari nama mapel ("Matematika Peminatan (XII)", "Fisika (X)")
    req_math_subj = EssayRequest(
        subject="Matematika Peminatan (XII)",
        student_answer="Q = 100 - 2P",
        reference_answers=["Q = 100 - 2P"],
    )
    assert req_math_subj.resolve_essay_mode() == "exact"
    flags_math = req_math_subj.get_preprocessing_flags()
    assert flags_math.remove_punctuation is False
    assert flags_math.convert_numbers is False
    assert flags_math.use_lemmatization is False
    assert flags_math.use_synonyms is False

    # 3. Trigger Conceptual dari nama mapel ("Informatika (XI)", "Sejarah Indonesia (X)")
    req_info = EssayRequest(
        subject="Informatika (XI)",
        student_answer="Algoritma adalah urutan langkah logis",
        reference_answers=["Algoritma merupakan langkah penyelesaian masalah"],
    )
    assert req_info.resolve_essay_mode() == "conceptual"
    flags_info = req_info.get_preprocessing_flags()
    assert flags_info.use_lemmatization is True
    assert flags_info.use_synonyms is False
    assert flags_info.preserve_years is True

    # 4. Smart Hybrid Trigger pada Ekonomi:
    #    - Tanpa math_steps -> conceptual
    #    - Dengan math_steps -> otomatis berubah menjadi exact
    req_econ_theory = EssayRequest(
        subject="Ekonomi (XI)",
        student_answer="Inflasi adalah kenaikan harga barang secara umum",
        reference_answers=["Inflasi adalah kenaikan harga secara umum dan terus-menerus"],
    )
    assert req_econ_theory.resolve_essay_mode() == "conceptual"

    req_econ_math = EssayRequest(
        subject="Ekonomi (XI)",
        student_answer="Q = 15 dan P = 30000",
        reference_answers=["Q = 15, P = 30000"],
        math_steps=[MathStepItem(equation="Q = 15", weight=1.0)],
        math_weight=1.0,
        rule_weight=0.0,
        lsa_weight=0.0,
    )
    assert req_econ_math.resolve_essay_mode() == "exact"

    # 5. Verifikasi response endpoint /grade menyertakan essay_mode yang aktif
    res_api = client.post("/grade", json={
        "subject": "Bahasa Inggris (X)",
        "student_answer": "Plants produce food using sunlight.",
        "reference_answers": ["Plants make food using sunlight."],
        "keywords": [{"keyword": "produce", "weight": 1.0}],
    }).json()
    assert res_api["essay_mode"] == "linguistic"


# ---------------------------------------------------------------------------
# Test 37: Regresi Mode Exact — Angka Non-4-Digit & Keyword Tanda Baca
# ---------------------------------------------------------------------------
def test_exact_mode_preserves_numbers_and_punctuation_keywords():
    from schemas import EssayRequest
    from nlp_pipeline.preprocessing import preprocess_text

    req = EssayRequest(
        subject="Matematika Wajib (XI)",
        student_answer="Nilai x = 15 dan y = 30000 serta 0.5",
        reference_answers=["Nilai x = 15 dan y = 30000 serta 0.5"],
        keywords=[
            {"keyword": "15", "weight": 1.0},
            {"keyword": "0.5", "weight": 1.0},
        ],
    )
    flags = req.get_preprocessing_flags()
    assert flags.preserve_years is False

    cleaned = preprocess_text(
        req.student_answer,
        remove_punctuation=flags.remove_punctuation,
        remove_stopwords=flags.remove_stopwords,
        use_lemmatization=flags.use_lemmatization,
        convert_numbers=flags.convert_numbers,
        preserve_years=flags.preserve_years,
    )
    assert "15" in cleaned
    assert "30000" in cleaned
    assert "0.5" in cleaned

    res_num = client.post("/grade", json={
        "subject": "Matematika Wajib (XI)",
        "student_answer": "Nilai x = 15 dan y = 30000 serta 0.5",
        "reference_answers": ["Nilai x = 15 dan y = 30000 serta 0.5"],
        "keywords": [
            {"keyword": "15", "weight": 1.0},
            {"keyword": "0.5", "weight": 1.0},
        ],
        "rule_weight": 0.5,
        "lsa_weight": 0.5,
    }).json()
    assert res_num["essay_mode"] == "exact"
    assert res_num["rule_based_score"] == 100.0
    assert res_num["final_score"] > 90.0

    # Non-strict keyword bertanda baca seperti "(15, 30000)" harus tetap cocok di mode exact
    res_paren = client.post("/grade", json={
        "subject": "Matematika Wajib (XI)",
        "student_answer": "Titik potong berada pada (15, 30000) dengan Q = 15",
        "reference_answers": ["Titik potong berada pada (15, 30000) dengan Q = 15"],
        "keywords": [{"keyword": "(15, 30000)", "weight": 1.0, "strict": False}],
        "math_steps": [{"equation": "Q = 15", "weight": 1.0}],
        "rule_weight": 0.5,
        "lsa_weight": 0.0,
        "math_weight": 0.5,
    }).json()
    assert res_paren["rule_based_score"] == 100.0
    assert res_paren["math_score"] == 100.0
    assert res_paren["final_score"] == 100.0


# ---------------------------------------------------------------------------
# Test 38: Regresi Math Evaluator — Desimal 0.xxx & Fungsi Reserved (sqrt)
# ---------------------------------------------------------------------------
def test_math_evaluator_decimal_zero_prefix_and_reserved_funcs():
    from nlp_pipeline.math_evaluator import extract_math_equations, calculate_math_score
    from schemas import MathStepItem

    extracted = extract_math_equations("x = 0.125")
    assert extracted == ["x = 0.125"]

    steps = [MathStepItem(equation="v = sqrt(2*g*h)", weight=1.0)]
    score = calculate_math_score("v = (2*g*h)**0.5", steps)
    assert score == 100.0


# ---------------------------------------------------------------------------
# Test 39: Regresi Normalisasi Kata Inggris saat Code-Switching
# ---------------------------------------------------------------------------
def test_english_word_normalization_in_indonesian_context():
    from nlp_pipeline.preprocessing import _is_known_english_word, _normalize_word

    assert _is_known_english_word("important") is True
    assert _is_known_english_word("running") is True
    assert _normalize_word("running", lang="id") == "run"
    assert _normalize_word("important", lang="id") == "important"


# ---------------------------------------------------------------------------
# Test 40: Endpoint Batch Grading (/grade-batch) — 1 Request untuk Banyak Soal
# ---------------------------------------------------------------------------
def test_grade_batch_endpoint_and_25_items():
    batch_payload = {
        "subject": "Bahasa Indonesia (XI)",
        "items": [
            {
                "id": i,
                "student_answer": "Teks eksposisi menyampaikan pendapat atau argumen disertai fakta yang jelas.",
                "reference_answers": [
                    "Teks eksposisi adalah teks yang mengemukakan gagasan atau pendapat disertai fakta."
                ],
                "keywords": [
                    {"keyword": "pendapat", "weight": 1.0},
                    {"keyword": "fakta", "weight": 1.0},
                ],
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "max_score": 4.0,
            }
            for i in range(1, 26)
        ],
    }

    res = client.post("/grade-batch", json=batch_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["total_items"] == 25
    assert len(data["results"]) == 25
    for idx, item_res in enumerate(data["results"], start=1):
        assert item_res["id"] == idx
        assert item_res["essay_mode"] == "linguistic"
        assert item_res["rule_based_score"] == 100.0
        # Sastrawi mempertahankan kata konten ('menyampaikan', 'jelas'), sehingga final_score ~67.16
        assert item_res["final_score"] > 65.0
        assert 0.0 < item_res["scaled_score"] <= 4.0


# ---------------------------------------------------------------------------
# Test 41: Batch Grading Grouping by id_soal + Tgate + True Corpus LSA + student_id
# ---------------------------------------------------------------------------
def test_grade_batch_grouped_by_id_soal_with_tgate_and_corpus_lsa():
    """
    Memastikan /grade-batch:
    1. Mengelompokkan jawaban siswa berdasarkan id_soal.
    2. Menjalankan preprocessing -> synonym expand -> rule-based -> cek Tgate.
    3. Siswa yang gagal Tgate langsung dikembalikan skor faktualnya (lsa_score = 0).
    4. Siswa yang lolos Tgate dinilai menggunakan LSA Sejati berbasis korpus soal tersebut.
    5. Mengembalikan nilai terpetakan sesuai student_id dan id_soal serta dinormalisasi ke max_score.
    """
    q1_ref = [
        "Fotosintesis adalah proses tumbuhan hijau membuat makanan berupa glukosa dan oksigen dengan bantuan cahaya matahari."
    ]
    q1_keywords = [
        {"keyword": "tumbuhan", "weight": 1.0},
        {"keyword": "makanan", "weight": 1.0},
        {"keyword": "matahari", "weight": 1.0},
        {"keyword": "oksigen", "weight": 1.0},
    ]

    q2_ref = [
        "Inflasi adalah kenaikan harga barang dan jasa secara umum dan terus-menerus dalam suatu periode waktu."
    ]
    q2_keywords = [
        {"keyword": "kenaikan harga", "weight": 2.0},
        {"keyword": "barang", "weight": 1.0},
        {"keyword": "terus-menerus", "weight": 1.0},
    ]

    batch_payload = {
        "subject": "Ilmu Pengetahuan Alam & Ekonomi",
        "items": [
            # Siswa 101 - Soal Q1 (Lolos Tgate=50 karena match 4/4 keyword = 100)
            {
                "id": "ans_101_q1",
                "id_soal": "Q1",
                "student_id": 101,
                "student_name": "Andi",
                "student_answer": "Fotosintesis merupakan proses tumbuhan hijau memasak makanan dan oksigen menggunakan sinar matahari.",
                "reference_answers": q1_ref,
                "keywords": q1_keywords,
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "tgate": 50.0,
                "max_score": 10.0,
            },
            # Siswa 102 - Soal Q2 (Lolos Tgate=50 karena match seluruh keyword)
            {
                "id": "ans_102_q2",
                "id_soal": "Q2",
                "student_id": 102,
                "student_name": "Budi",
                "student_answer": "Inflasi yaitu kenaikan harga barang serta jasa yang terjadi secara terus-menerus.",
                "reference_answers": q2_ref,
                "keywords": q2_keywords,
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "tgate": 50.0,
                "max_score": 20.0,
            },
            # Siswa 102 - Soal Q1 (Lolos Tgate=50 karena match 3/4 keyword = 75 >= 50)
            {
                "id": "ans_102_q1",
                "id_soal": "Q1",
                "student_id": 102,
                "student_name": "Budi",
                "student_answer": "Proses tumbuhan membuat makanan sendiri dengan bantuan cahaya matahari.",
                "reference_answers": q1_ref,
                "keywords": q1_keywords,
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "tgate": 50.0,
                "max_score": 10.0,
            },
            # Siswa 103 - Soal Q1 (GAGAL Tgate=50 karena hanya match 1/4 keyword = 25 < 50)
            {
                "id": "ans_103_q1",
                "id_soal": "Q1",
                "student_id": 103,
                "student_name": "Citra",
                "student_answer": "Tumbuhan berada di halaman sekolah.",
                "reference_answers": q1_ref,
                "keywords": q1_keywords,
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "tgate": 50.0,
                "max_score": 10.0,
            },
        ],
    }

    res = client.post("/grade-batch", json=batch_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["total_items"] == 4
    results = data["results"]

    # 1. Cek Siswa 101 - Q1 (Lolos Tgate, LSA aktif)
    r_101_q1 = results[0]
    assert r_101_q1["id"] == "ans_101_q1"
    assert r_101_q1["id_soal"] == "Q1"
    assert r_101_q1["student_id"] == 101
    assert r_101_q1["student_name"] == "Andi"
    assert r_101_q1["rule_based_score"] == 100.0
    assert r_101_q1["lsa_score"] > 0.0
    assert r_101_q1["scaled_score"] == pytest.approx((r_101_q1["final_score"] / 100.0) * 10.0, abs=0.05)

    # 2. Cek Siswa 102 - Q2 (Lolos Tgate, max_score = 20.0)
    r_102_q2 = results[1]
    assert r_102_q2["id_soal"] == "Q2"
    assert r_102_q2["student_id"] == 102
    assert r_102_q2["rule_based_score"] == 100.0
    assert r_102_q2["lsa_score"] > 0.0
    assert r_102_q2["scaled_score"] == pytest.approx((r_102_q2["final_score"] / 100.0) * 20.0, abs=0.05)

    # 3. Cek Siswa 102 - Q1 (Lolos Tgate, satu korpus dengan Siswa 101 di Q1)
    r_102_q1 = results[2]
    assert r_102_q1["id_soal"] == "Q1"
    assert r_102_q1["student_id"] == 102
    assert r_102_q1["rule_based_score"] == 75.0
    assert r_102_q1["lsa_score"] > 0.0

    # 4. Cek Siswa 103 - Q1 (Gagal Tgate -> LSA = 0.0, final_score = skor faktual * rule_weight)
    r_103_q1 = results[3]
    assert r_103_q1["id_soal"] == "Q1"
    assert r_103_q1["student_id"] == 103
    assert r_103_q1["rule_based_score"] == 25.0
    assert r_103_q1["lsa_score"] == 0.0
    assert r_103_q1["final_score"] == pytest.approx(12.5, abs=0.05)
    assert r_103_q1["scaled_score"] == pytest.approx(1.25, abs=0.05)


# ---------------------------------------------------------------------------
# Test 42: Batch Grading Format Terstruktur (questions + answers)
# ---------------------------------------------------------------------------
def test_grade_batch_structured_questions_and_answers():
    """
    Memastikan Sistem Informasi Asesmen juga dapat mengirimkan daftar `questions`
    (kunci jawaban, kata kunci, bobot, tgate, max_score per id_soal) dan daftar
    `answers` seluruh siswa tanpa harus menduplikasi kunci jawaban di setiap item siswa.
    """
    payload = {
        "subject": "Sejarah Indonesia",
        "questions": [
            {
                "id_soal": 501,
                "reference_answers": [
                    "Proklamasi kemerdekaan Indonesia dibacakan oleh Soekarno dan Mohammad Hatta pada 17 Agustus 1945 di Jakarta."
                ],
                "keywords": [
                    {"keyword": "Soekarno", "weight": 1.0},
                    {"keyword": "17 Agustus 1945", "weight": 1.0},
                    {"keyword": "kemerdekaan", "weight": 1.0},
                ],
                "rule_weight": 0.5,
                "lsa_weight": 0.5,
                "tgate": 50.0,
                "max_score": 5.0,
            }
        ],
        "answers": [
            {
                "id": 9001,
                "student_id": "S01",
                "student_name": "Dewi",
                "id_soal": 501,
                "student_answer": "Soekarno membacakan proklamasi kemerdekaan Indonesia pada tanggal 17 Agustus 1945.",
            },
            {
                "id": 9002,
                "student_id": "S02",
                "student_name": "Eko",
                "id_soal": 501,
                "student_answer": "Kemerdekaan bangsa Indonesia diproklamasikan oleh Soekarno pada 17 Agustus 1945 di Jakarta.",
            },
            {
                "id": 9003,
                "student_id": "S03",
                "student_name": "Fajar",
                "id_soal": 501,
                "student_answer": "Saya tidak tahu jawabannya.",
            },
        ],
    }

    res = client.post("/grade-batch", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["total_items"] == 3
    r1, r2, r3 = data["results"]

    assert r1["student_id"] == "S01"
    assert r1["id_soal"] == 501
    assert r1["rule_based_score"] == 100.0
    assert r1["lsa_score"] > 0.0
    assert 0.0 < r1["scaled_score"] <= 5.0

    assert r2["student_id"] == "S02"
    assert r2["id_soal"] == 501
    assert r2["rule_based_score"] == 100.0
    assert r2["lsa_score"] > 0.0

    # S03 gagal Tgate (skor faktual 0)
    assert r3["student_id"] == "S03"
    assert r3["id_soal"] == 501
    assert r3["rule_based_score"] == 0.0
    assert r3["lsa_score"] == 0.0
    assert r3["final_score"] == 0.0
    assert r3["scaled_score"] == 0.0


# ---------------------------------------------------------------------------
# Test 43: Stopword Removal Bahasa Indonesia berbasis Sastrawi
# ---------------------------------------------------------------------------
def test_sastrawi_indonesian_stopwords():
    from nlp_pipeline.preprocessing import preprocess_text, STOP_WORDS

    # 1. Kata tugas/informal dari daftar Sastrawi masuk ke STOP_WORDS & terhapus
    for sw in ("yang", "adalah", "dan", "untuk", "dengan", "dll", "nggak"):
        assert sw in STOP_WORDS

    # 2. Kata negasi & bilangan yang ada di daftar mentah Sastrawi tetap dilindungi
    for protected in ("tidak", "belum", "tanpa", "dua"):
        assert protected not in STOP_WORDS

    # 3. Kata konten bermakna (yang dulu terhapus oleh NLTK) kini dipertahankan,
    #    sehingga frasa negasi seperti "tidak naik" tetap utuh
    out_neg = preprocess_text("Harga barang yang ada di pasar tidak naik dan tidak turun.")
    tokens_neg = out_neg.split()
    assert "yang" not in tokens_neg
    assert "dan" not in tokens_neg
    assert "di" not in tokens_neg
    assert "tidak" in tokens_neg
    assert "naik" in tokens_neg
    assert "turun" in tokens_neg

    # 4. Kata sifat/kuantitas penting tetap terjaga
    out_content = preprocess_text("Jumlah waktu yang jelas serta ukuran besar atau kecil.")
    tokens_content = out_content.split()
    for content_word in ("jumlah", "waktu", "jelas", "besar", "kecil"):
        assert content_word in tokens_content
    assert "yang" not in tokens_content
    assert "atau" not in tokens_content


# ---------------------------------------------------------------------------
# Test 44: Kalkulasi Metrik NMAE dan NRMSE pada evaluate_model.py
# ---------------------------------------------------------------------------
def test_evaluate_model_nmae_and_nrmse_metrics():
    import math
    import pandas as pd
    from evaluate_model import compute_item_errors, summarize_error_metrics

    # Item 1: max_score = 4.0, error = |3.0 - 2.0| = 1.0 -> norm_error = 0.25
    e1 = compute_item_errors(teacher_score=3.0, ai_score=2.0, max_score=4.0)
    # Item 2: max_score = 10.0, error = |8.0 - 5.0| = 3.0 -> norm_error = 0.30
    e2 = compute_item_errors(teacher_score=8.0, ai_score=5.0, max_score=10.0)

    assert math.isclose(e1["abs_error"], 1.0)
    assert math.isclose(e1["norm_abs_error"], 0.25)
    assert math.isclose(e1["norm_squared_error"], 0.0625)

    assert math.isclose(e2["abs_error"], 3.0)
    assert math.isclose(e2["norm_abs_error"], 0.30)
    assert math.isclose(e2["norm_squared_error"], 0.09)

    df = pd.DataFrame([e1, e2])
    summary = summarize_error_metrics(df)

    assert math.isclose(summary["mae"], 2.0)
    assert math.isclose(summary["rmse"], math.sqrt((1.0 + 9.0) / 2.0))
    assert math.isclose(summary["nmae"], (0.25 + 0.30) / 2.0)
    assert math.isclose(summary["nrmse"], math.sqrt((0.0625 + 0.09) / 2.0))

    # Fallback aman bila max_score <= 0 atau DataFrame kosong
    e_zero = compute_item_errors(teacher_score=5.0, ai_score=2.0, max_score=0.0)
    assert e_zero["norm_abs_error"] == 0.0
    assert e_zero["norm_squared_error"] == 0.0
    empty_summary = summarize_error_metrics(pd.DataFrame())
    assert empty_summary["nmae"] == 0.0 and empty_summary["nrmse"] == 0.0


# ---------------------------------------------------------------------------
# Test 45: Penamaan File Output Evaluasi dengan Timestamp Jam (Anti-Overwrite)
# ---------------------------------------------------------------------------
def test_evaluate_model_unique_timestamp_output_paths(tmp_path):
    import os
    from datetime import datetime
    from evaluate_model import format_run_timestamp, build_unique_output_path

    fixed_dt = datetime(2026, 12, 10, 15, 34, 31)
    ts = format_run_timestamp(fixed_dt)
    assert ts == "20261210_153431"

    p1 = build_unique_output_path(
        str(tmp_path), "evaluation_bahasa_indonesia_detailed", ".xlsx", timestamp=ts
    )
    assert os.path.basename(p1) == "evaluation_bahasa_indonesia_detailed_20261210_153431.xlsx"
    with open(p1, "w", encoding="utf-8") as f:
        f.write("run1")

    # Jika pengujian kedua selesai pada detik yang persis sama, file lama tidak ditimpa
    p2 = build_unique_output_path(
        str(tmp_path), "evaluation_bahasa_indonesia_detailed", ".xlsx", timestamp=ts
    )
    assert os.path.basename(p2) == "evaluation_bahasa_indonesia_detailed_20261210_153431_1.xlsx"
    assert p1 != p2


# ---------------------------------------------------------------------------
# Test 46: Normalisasi Variabel Kontekstual (Q/Qd/Qs, P/Pd/Ps) & Ekstraksi Panah/Prosa
# ---------------------------------------------------------------------------
def test_math_contextual_variable_normalization_and_extraction():
    from nlp_pipeline.math_evaluator import calculate_math_score, extract_math_equations
    from schemas import MathStepItem

    # 1. Soal fungsi tunggal (hanya Qd, tanpa Qs): Q generik & Pd disatukan, tapi Qs tetap ditolak
    q1_steps = [
        MathStepItem(equation="(P - 12000)/4000 = (Q - 4000)/-2000", weight=2.0),
        MathStepItem(equation="Qd = 10000 - 0.5*P", weight=18.0),
    ]
    assert calculate_math_score(
        "(P - 12.000)/4000 = (Q - 4000)/-2000\nQ = 10.000 - 0,5P", q1_steps
    ) == 100.0
    assert calculate_math_score(
        "(Pd - 12.000)/4000 = (Qd - 4000)/-2000\nQd = -0,5Pd + 10.000", q1_steps
    ) == 100.0
    assert calculate_math_score(
        "(Q - 4000)/(2000 - 4000) = (P - 12000)/(16000 - 12000) → (Q - 4000)/-2000 = (P - 12000)/4000\n"
        "So, the demand function is Qd = 10.000 - 0,5P",
        q1_steps,
    ) == 100.0
    # Jika siswa salah menuliskan Qs pada soal permintaan, langkah Qd tidak boleh cocok
    assert calculate_math_score("Qs = 10.000 - 0,5P", q1_steps) == 0.0

    # 2. Soal fungsi tunggal penawaran (Qs): Q generik, Ps, ribuan di awal baris, & baris lanjutan '='
    q2_steps = [
        MathStepItem(equation="(P - 25000)/20000 = (Q - 500)/400", weight=2.0),
        MathStepItem(equation="Qs = 0.02*P", weight=18.0),
    ]
    assert calculate_math_score(
        "(Ps - 25.000)/20.000 = (Qs - 500)/400\n20.000Qs = 400Ps\nQs = 0,02Ps", q2_steps
    ) == 100.0
    assert calculate_math_score(
        "(P - 25.000)/20.000 = (Q - 500)/400\n20.000Q = 400P\nQ = 400P/20.000\n= 0,02P", q2_steps
    ) == 100.0
    assert "20000Q = 400P" in extract_math_equations("20.000Q = 400P", expected_steps=q2_steps)
    assert calculate_math_score("Qd = 0,02P", q2_steps) == 0.0

    # 3. Soal dua fungsi sekaligus (Qd DAN Qs): Qd dan Qs tidak boleh disatukan/tertukar
    q3a_steps = [
        MathStepItem(equation="Qd = 30 - 0.0005*P", weight=5.0),
        MathStepItem(equation="Qs = 0.0005*P", weight=5.0),
    ]
    assert calculate_math_score("Qd = 30 - 0,0005Pd\nQs = -10Ps/-20.000", q3a_steps) == 100.0
    # Tertukar antara Qd dan Qs -> skor 0
    assert calculate_math_score("Qs = 30 - 0,0005P\nQd = 0,0005P", q3a_steps) == 0.0

    # 4. Panah Unicode '→' dan label pengantar 'substitute P to Qd :' (Kasus Soal 4a)
    q4a_steps = [
        MathStepItem(equation="18 = 4*P", weight=3.0),
        MathStepItem(equation="P = 4.5", weight=7.0),
    ]
    ans_4a = (
        "dik : Qd = 12 - P\nQs = -6 + 3P\n"
        "Qd = Qs → 12 - P = -6 + 3P → 18 = 4P → P = 4,5\n"
        "substitute P to Qd : Q = 12 - 4,5 → Q = 7,5"
    )
    assert calculate_math_score(ans_4a, q4a_steps) == 100.0
    # Desimal '0.5P' di awal baris tidak terpotong oleh penghapus nomor soal
    assert "0.5P + Q = 10000" in extract_math_equations("0.5P + Q = 10.000")


# ---------------------------------------------------------------------------
# Test 47: Flag Ablasi Proteksi Stopword (protect_stopwords=False / --no-stopword-protection)
# ---------------------------------------------------------------------------
def test_no_stopword_protection_flag():
    from nlp_pipeline.preprocessing import preprocess_text

    # 1. Preprocessing: default protect_stopwords=True melindungi kata negasi ('tidak', 'not') & bilangan ('dua')
    sample_id = "Harga tidak naik dan ada dua alasan."
    tokens_prot = preprocess_text(sample_id, remove_stopwords=True, protect_stopwords=True).split()
    tokens_unprot = preprocess_text(sample_id, remove_stopwords=True, protect_stopwords=False).split()
    assert "tidak" in tokens_prot and "dua" in tokens_prot
    assert "tidak" not in tokens_unprot and "dua" not in tokens_unprot

    sample_en = "The price did not rise."
    en_prot = preprocess_text(sample_en, remove_stopwords=True, protect_stopwords=True).split()
    en_unprot = preprocess_text(sample_en, remove_stopwords=True, protect_stopwords=False).split()
    assert "not" in en_prot
    assert "not" not in en_unprot

    # 2a. Rule-Based via /grade (Phrasal Verb / Frasa ber-stopword 'look after' vs 'look for'):
    #     Default protect_stopwords=True menjaga 'after' pada kata kunci non-strict agar tidak salah cocok ke 'look for'.
    payload_phrase = {
        "student_answer": "Nurses look for patients in the hospital.",
        "reference_answers": ["Nurses look after patients in the hospital."],
        "keywords": [{"keyword": "look after", "weight": 1.0, "strict": False}],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
        "remove_stopwords": True,
    }
    resp_default = client.post("/grade", json=payload_phrase)
    assert resp_default.status_code == 200
    assert resp_default.json()["rule_based_score"] == 0.0

    resp_no_prot = client.post("/grade", json={**payload_phrase, "protect_stopwords": False})
    assert resp_no_prot.status_code == 200
    # Tanpa proteksi stopword, 'after' terhapus dari 'look after' -> tersisa 'look' -> false positive cocok
    assert resp_no_prot.json()["rule_based_score"] == 100.0

    # 2b. Rule-Based via /grade (Frasa negasi Bahasa Indonesia 'tidak naik' vs jawaban positif 'naik'):
    payload_id_neg_kw = {
        "student_answer": "Harga barang naik di pasar.",
        "reference_answers": ["Harga barang tidak naik di pasar."],
        "keywords": [{"keyword": "tidak naik", "weight": 1.0, "strict": False}],
        "rule_weight": 1.0,
        "lsa_weight": 0.0,
        "remove_stopwords": True,
    }
    assert client.post("/grade", json=payload_id_neg_kw).json()["rule_based_score"] == 0.0
    assert client.post("/grade", json={**payload_id_neg_kw, "protect_stopwords": False}).json()["rule_based_score"] == 100.0

    # 3. LSA Negation Sensitivity via /grade: tanpa proteksi stopword, 'tidak' hilang sehingga skor LSA = 100
    payload_lsa_neg = {
        "student_answer": "Harga barang tidak naik drastis di pasar.",
        "reference_answers": ["Harga barang naik drastis di pasar."],
        "keywords": [],
        "rule_weight": 0.0,
        "lsa_weight": 1.0,
        "remove_stopwords": True,
    }
    lsa_prot_score = client.post("/grade", json={**payload_lsa_neg, "protect_stopwords": True}).json()["lsa_score"]
    lsa_unprot_score = client.post("/grade", json={**payload_lsa_neg, "protect_stopwords": False}).json()["lsa_score"]
    assert lsa_prot_score < 100.0
    assert lsa_unprot_score == 100.0

    # 4. Propagasi protect_stopwords=False pada endpoint /grade-batch (QuestionConfigInput)
    batch_payload = {
        "questions": [
            {
                "id_soal": "Q1",
                "reference_answers": ["Nurses look after patients in the hospital."],
                "keywords": [{"keyword": "look after", "weight": 1.0, "strict": False}],
                "rule_weight": 1.0,
                "lsa_weight": 0.0,
                "remove_stopwords": True,
                "protect_stopwords": False,
                "students": [
                    {"student_id": "S1", "student_answer": "Nurses look for patients in the hospital."}
                ],
            }
        ]
    }
    batch_resp = client.post("/grade-batch", json=batch_payload)
    assert batch_resp.status_code == 200
    assert batch_resp.json()["results"][0]["rule_based_score"] == 100.0










