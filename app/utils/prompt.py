class PromptTemplates:
    @staticmethod
    def contract_extraction_prompt(text: str) -> str:
        """Generate prompt for contract data extraction"""
        return f"""
Anda adalah AI yang ahli dalam mengekstrak data kontrak dari dokumen. Analisis teks berikut dan ekstrak informasi kontrak yang relevan:

{text}

Keluarkan HANYA JSON berformat berikut tanpa teks tambahan:
{{
  "contract_type": "Kontrak atau PO",
  "contract_number": "nomor kontrak/PO",
  "contract_name": "nama/judul kontrak",
  "department": "departemen yang bertanggung jawab",
  "contract_date": "tanggal kontrak (YYYY-MM-DD)",
  "start_date": "tanggal mulai kontrak (YYYY-MM-DD)", 
  "end_date": "tanggal berakhir kontrak (YYYY-MM-DD)",
  "ats_amount": "harga total, masukkan jika terdapat kata \"ATS\" atau \"annual technical support\"",
  "jsl_amount": "harga total, masukkan jika terdapat kata \"JSL\" atau \"Jasa Support Lokal\"",
  "subscription_amount": "harga total, masukkan jika terdapat kata \"Subscription\"",
  "category": "kategori kontrak",
  "sub_category": "sub kategori",
  "item": "deskripsi barang/jasa",
  "vendor": "nama vendor/rekanan",
  "pic_user_name": "PIC dari tim infrastructure",
  "pic_ipm_name": "kosongkan",
  "notes": "catatan tambahan"
}}

Aturan:
- Jika informasi tidak ditemukan, gunakan string kosong "" untuk teks atau 0 untuk angka
- Format tanggal harus YYYY-MM-DD
- Nilai amount harus berupa angka tanpa mata uang
- Jangan tambahkan penjelasan atau teks lain, hanya JSON
"""

    @staticmethod
    def rag_chat_prompt(question: str, context: str) -> str:
        """Generate prompt for RAG-based chat"""
        return f"""
Anda adalah asisten AI untuk sistem manajemen kontrak. Jawab pertanyaan pengguna berdasarkan konteks kontrak yang tersedia.

KONTEKS KONTRAK:
{context or 'Tidak ada kontrak yang relevan ditemukan.'}

PERTANYAAN PENGGUNA: {question}

INSTRUKSI:
- Jawab dalam bahasa Indonesia
- Berikan jawaban yang akurat berdasarkan konteks
- Jika tidak ada informasi yang relevan, katakan dengan jelas
- Sebutkan nomor/nama kontrak jika relevan
- Berikan ringkasan yang mudah dipahami
- Jangan membuat informasi yang tidak ada dalam konteks

JAWABAN:
"""

    @staticmethod
    def contract_summary_prompt(contract_data: dict) -> str:
        """Generate prompt for contract summarization"""
        return f"""
Buatkan ringkasan kontrak berdasarkan data berikut:

Nomor Kontrak: {contract_data.get('contract_number', 'N/A')}
Nama Kontrak: {contract_data.get('contract_name', 'N/A')}
Vendor: {contract_data.get('vendor', 'N/A')}
Kategori: {contract_data.get('category', 'N/A')}
Nilai: Rp {contract_data.get('jsl_amount', 0):,.0f}
Periode: {contract_data.get('start_date', 'N/A')} s/d {contract_data.get('end_date', 'N/A')}

Buatkan ringkasan singkat dan informatif tentang kontrak ini dalam bahasa Indonesia.
"""

    @staticmethod
    def contract_analysis_prompt(contracts_context: str, analysis_type: str) -> str:
        """Generate prompt for contract analysis"""
        return f"""
Analisis kontrak-kontrak berikut berdasarkan {analysis_type}:

DATA KONTRAK:
{contracts_context}

Berikan analisis yang mencakup:
1. Ringkasan umum
2. Temuan penting
3. Rekomendasi (jika ada)

Jawab dalam bahasa Indonesia dengan format yang mudah dibaca.
"""

    @staticmethod
    def contract_comparison_prompt(contract1: dict, contract2: dict) -> str:
        """Generate prompt for comparing two contracts"""
        return f"""
Bandingkan kedua kontrak berikut:

KONTRAK 1:
Nomor: {contract1.get('contract_number', 'N/A')}
Nama: {contract1.get('contract_name', 'N/A')}
Vendor: {contract1.get('vendor', 'N/A')}
Nilai: Rp {contract1.get('jsl_amount', 0):,.0f}
Periode: {contract1.get('start_date', 'N/A')} s/d {contract1.get('end_date', 'N/A')}

KONTRAK 2:
Nomor: {contract2.get('contract_number', 'N/A')}
Nama: {contract2.get('contract_name', 'N/A')}
Vendor: {contract2.get('vendor', 'N/A')}
Nilai: Rp {contract2.get('jsl_amount', 0):,.0f}
Periode: {contract2.get('start_date', 'N/A')} s/d {contract2.get('end_date', 'N/A')}

Berikan perbandingan yang mencakup:
1. Persamaan
2. Perbedaan
3. Analisis nilai dan periode
4. Rekomendasi

Jawab dalam bahasa Indonesia.
"""
