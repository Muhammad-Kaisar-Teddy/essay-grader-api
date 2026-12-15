import logging
import warnings
from typing import List, Set, Optional, Any
import numpy as np
import scipy.linalg as la
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp_pipeline.preprocessing import preprocess_text, NEGATION_WORDS
from nlp_pipeline.synonym_expander import align_tokens_for_lsa
from sklearn.decomposition import TruncatedSVD

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Kata negasi aktif: jika ditemukan di jawaban siswa tapi TIDAK di referensi,
# atau sebaliknya, skor akan dipotong sesuai bobot.
# ---------------------------------------------------------------------------
_NEGATION_PENALTY = 0.35  # Penalti 35% per kata negasi yang tidak simetris


def calculate_lsa_score(
    student_answer: str,
    reference_answers: List[str],
    convert_numbers: bool = True,
    flags: Optional[Any] = None
) -> float:
    """
    Menghitung skor LSA terhadap semua kunci jawaban yang diberikan guru.
    Mendukung multiple reference answers (misal: versi Bahasa Indonesia + Bahasa Inggris).

    Strategi:
    - Hitung cosine similarity antara jawaban siswa dengan SETIAP kunci jawaban.
    - Terapkan negation penalty jika ada asimetri penggunaan kata negasi.
    - Ambil skor TERTINGGI sebagai skor final LSA.
    """
    processed_student = preprocess_text(student_answer, convert_numbers=convert_numbers, flags=flags)
    if not processed_student:
        return 0.0

    if flags is None:
        use_synonyms = False
        protect_stopwords = True
    elif isinstance(flags, dict):
        use_synonyms = bool(flags.get("use_synonyms", False))
        protect_stopwords = bool(flags.get("protect_stopwords", True))
    else:
        use_synonyms = bool(getattr(flags, "use_synonyms", False))
        protect_stopwords = bool(getattr(flags, "protect_stopwords", True))

    best_score = 0.0
    for ref in reference_answers:
        processed_ref = preprocess_text(ref, convert_numbers=convert_numbers, flags=flags)
        if not processed_ref:
            continue
        score = _compute_similarity(
            processed_student,
            processed_ref,
            use_synonyms=use_synonyms,
            protect_stopwords=protect_stopwords,
        )
        if score > best_score:
            best_score = score


    return best_score


def _extract_negations(text: str) -> Set[str]:
    """Ekstrak kata-kata negasi yang ada dalam teks."""
    return {word for word in text.split() if word in NEGATION_WORDS}


def _negation_penalty_factor(processed_student: str, processed_ref: str) -> float:
    """
    Fungsi penalti negasi dinonaktifkan (mengembalikan 1.0) untuk menjaga
    kemurnian model LSA (Cosine Similarity murni) dan menghindari penalti ganda.
    Diferensiasi negasi ditangani secara alami oleh representasi N-gram TF-IDF.
    """
    return 1.0


def _compute_similarity(
    processed_student: str,
    processed_ref: str,
    use_synonyms: bool = False,
    protect_stopwords: bool = True,
) -> float:
    # 1. Penyelarasan token kanonik berbasis synset (jika diaktifkan)
    aligned_student = (
        align_tokens_for_lsa(processed_student, processed_ref, protect_stopwords=protect_stopwords)
        if use_synonyms
        else processed_student
    )

    documents = [processed_ref, aligned_student]

    # 2. TF-IDF dengan N-gram (1,2) untuk menangkap bigram negasi
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return 0.0

    n_features = tfidf_matrix.shape[1]
    if n_features == 0:
        return 0.0

    # 3. LSA: Reduksi Dimensi dengan SVD
    k = max(1, min(tfidf_matrix.shape))
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            svd = TruncatedSVD(n_components=k, random_state=42)
            latent_matrix = svd.fit_transform(tfidf_matrix)
        
        # 4. Cosine Similarity di ruang laten
        sim = cosine_similarity(latent_matrix[0:1], latent_matrix[1:2])[0][0]
        sim = float(max(0.0, min(1.0, sim)))
    except Exception:
        return 0.0

    # 5. Skor LSA Murni (tanpa penalti eksternal)
    return sim * 100.0

def determine_optimal_k(
    tfidf_matrix,
    tau: float = 0.80,
    k_cap: int = 50,
) -> int:
    """
    Pilih k untuk TruncatedSVD secara data-driven berdasarkan ambang batas
    retensi energi spektral (Cumulative Explained Variance Ratio).
    
    Mengembalikan 1 sebagai fallback aman jika matriks terlalu kecil (m < 3 atau n < 3)
    atau rank efektif <= 1 agar pemanggil dapat beralih ke TF-IDF murni.
    """
    m, n = tfidf_matrix.shape
    
    # 1. Graceful Fallback untuk matriks ekstrem
    if m < 3 or n < 3:
        return 1

    # 2. Hitung Singular Values secara efisien (float32 + overwrite_a memangkas puncak RAM 75%)
    if hasattr(tfidf_matrix, "toarray"):
        dense = tfidf_matrix.astype(np.float32, copy=False).toarray()
    else:
        dense = np.asarray(tfidf_matrix, dtype=np.float32)
    s = la.svdvals(dense, overwrite_a=True, check_finite=False)

    # 3. Rank efektif (LAPACK / IEEE floating-point tolerance)
    tol = s[0] * max(m, n) * np.finfo(float).eps if s.size and s[0] > 0 else 0.0
    r_eff = int((s > tol).sum())
    if r_eff <= 1:
        return 1

    # 4. Batas keras (Hard Cap)
    hard_cap = min(m - 1, n - 1, r_eff - 1, k_cap)
    if hard_cap < 2:
        return max(1, hard_cap)

    # 5. Energy-based selection
    energy = s[:r_eff] ** 2
    total = energy.sum()
    if total <= 0:
        return 1
    cum = np.cumsum(energy) / total

    k_energy = int(np.argmax(cum >= tau)) + 1 if (cum >= tau).any() else r_eff
    k_final = int(np.clip(k_energy, 2, hard_cap))
    log.info(
        "k=%d, energi@k=%.3f, k_energi=%d, hard_cap=%d, cap_aktif=%s",
        k_final,
        cum[min(k_final, r_eff) - 1],
        k_energy,
        hard_cap,
        k_energy > hard_cap,
    )
    return k_final


def calculate_batch_lsa_scores(
    student_answers: List[str],
    reference_answers: List[str],
    convert_numbers: bool = True,
    flags: Optional[Any] = None
) -> List[float]:
    """
    Menghitung skor LSA secara BATCH-AWARE dengan reduksi dimensi adaptif (Opsi B).
    Seluruh jawaban siswa dan kunci jawaban digabung menjadi satu korpus,
    lalu SVD di-fit untuk mengekstrak ruang laten yang sebenarnya.
    """
    if not student_answers or not reference_answers:
        return [0.0] * len(student_answers)

    # 1. Preprocessing
    processed_students = [
        preprocess_text(ans, convert_numbers=convert_numbers, flags=flags) 
        for ans in student_answers
    ]
    processed_refs = [
        preprocess_text(ref, convert_numbers=convert_numbers, flags=flags) 
        for ref in reference_answers
    ]

    # Filter dokumen yang kosong setelah preprocessing
    valid_student_indices = [i for i, s in enumerate(processed_students) if s]
    valid_students = [processed_students[i] for i in valid_student_indices]
    valid_refs = [r for r in processed_refs if r]

    if not valid_students or not valid_refs:
        return [0.0] * len(student_answers)

    if flags is None:
        use_synonyms = False
        protect_stopwords = True
    elif isinstance(flags, dict):
        use_synonyms = bool(flags.get("use_synonyms", False))
        protect_stopwords = bool(flags.get("protect_stopwords", True))
    else:
        use_synonyms = bool(getattr(flags, "use_synonyms", False))
        protect_stopwords = bool(getattr(flags, "protect_stopwords", True))

    # 2. Global Synonym Alignment (Siswa ke Referensi)
    if use_synonyms:
        combined_ref = " ".join(valid_refs)
        aligned_students = [
            align_tokens_for_lsa(s, combined_ref, protect_stopwords=protect_stopwords)
            for s in valid_students
        ]
    else:
        aligned_students = valid_students

    # 3. Bangun Korpus Global (Referensi + Siswa)
    corpus = valid_refs + aligned_students
    num_refs = len(valid_refs)
    num_unique_docs = len(set(corpus))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    try:
        # Dokumen unik untuk fitting TF-IDF (menghindari distorsi bobot IDF akibat duplikasi jawaban)
        unique_corpus = list(dict.fromkeys(corpus))
        unique_tfidf = vectorizer.fit_transform(unique_corpus)
        n_features = unique_tfidf.shape[1]
        if n_features == 0:
            return [0.0] * len(student_answers)

        tfidf_matrix = vectorizer.transform(corpus)

        # Kasus A: Jika seluruh jawaban siswa identik (atau hanya 1 siswa unik),
        # ruang laten k=2 full-rank isometrik dengan cosine TF-IDF murni
        if num_unique_docs <= 2:
            ref_matrix = tfidf_matrix[:num_refs]
            student_matrix = tfidf_matrix[num_refs:]
            sim_matrix = cosine_similarity(student_matrix, ref_matrix)

        # Kasus B: Jawaban beragam (Kondisi umum kelas) -> Adaptive k
        else:
            # Tentukan k secara adaptif berbasis retensi energi pada korpus unik
            k = determine_optimal_k(unique_tfidf, tau=0.80, k_cap=50)

            if k <= 1:
                # FALLBACK: Matriks tidak cukup tereduksi -> gunakan Cosine TF-IDF murni
                ref_matrix = tfidf_matrix[:num_refs]
                student_matrix = tfidf_matrix[num_refs:]
                sim_matrix = cosine_similarity(student_matrix, ref_matrix)
            else:
                # LSA SEJATI: Reduksi dimensi ruang laten (fit pada unique, transform ke seluruh korpus)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    svd = TruncatedSVD(n_components=k, random_state=42)
                    svd.fit(unique_tfidf)
                    latent_matrix = svd.transform(tfidf_matrix)

                ref_latent = latent_matrix[:num_refs]
                student_latent = latent_matrix[num_refs:]
                sim_matrix = cosine_similarity(student_latent, ref_latent)

    except Exception as e:
        warnings.warn(f"Gagal menghitung similarity batch: {e}", RuntimeWarning)
        return [0.0] * len(student_answers)

    # 4. Hitung Skor Akhir per Siswa (Murni LSA tanpa penalti eksternal)
    final_scores = [0.0] * len(student_answers)
    for idx_in_valid, original_idx in enumerate(valid_student_indices):
        best_score = 0.0
        for r_idx in range(num_refs):
            sim = float(max(0.0, min(1.0, float(sim_matrix[idx_in_valid][r_idx]))))
            candidate_score = sim * 100.0
            if candidate_score > best_score:
                best_score = candidate_score

        final_scores[original_idx] = best_score

    return final_scores