from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from ..services.vector_store import VectorStore
from ..services.embedder import EmbedderService
from ..services.ollama import OllamaService
from ..services.contract_query import ContractQueryService
from ..utils.prompt import PromptTemplates

router = APIRouter()

class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    max_results: int = 5
    contract_id: Optional[int] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    session_id: Optional[str] = None
    confidence: Optional[float] = None

class SearchRequest(BaseModel):
    query: str
    limit: int = 5
    contract_id: Optional[int] = None

@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):
    """Ask question about contracts using RAG with intelligent query routing"""
    try:
        # Initialize services
        contract_query = ContractQueryService()
        
        # Analyze the question to determine if we need direct database query
        intent = contract_query.analyze_question_intent(request.question)
        
        # Enhanced logging for debugging
        print(f"User question: {request.question}")
        print(f"Detected intent: {intent}")
        
        # Handle help/guidance requests
        if intent['type'] == 'help':
            help_answer = """🤖 **Contract Management AI Assistant - Capabilities Guide**

🧠 **What this LLM can do for Contract Management:**

� **Direct Database Queries (No LLM Processing):**
• "kontrak 007" → Find all contracts containing "007"
• "contract CN-2024-012" → Get detailed contract information
• "berapa jumlah kontrak tahun ini?" → Time-based analytics
• "total nilai kontrak kategori IT" → Category-based analysis
• "prediksi kontrak tahun depan" → Predictive analytics

🤖 **Mistral LLM-Powered Queries (Natural Language Understanding):**
• "Jelaskan kewajiban vendor dalam kontrak CN-2024-012" → Contract interpretation
• "Apa risiko jika kontrak dengan PT ABC tidak diperpanjang?" → Risk analysis
• "Bandingkan performa vendor ISS vs PT Modern Interior" → Comparative analysis
• "Apakah kontrak software kita sudah sesuai standar industry?" → Compliance assessment
• "Berikan rekomendasi vendor terbaik untuk kategori IT" → Recommendation engine
• "Analisis pola pembayaran yang tidak normal" → Pattern recognition
• "Ringkaskan semua kontrak yang bermasalah tahun ini" → Document summarization
• "Apa dampak inflasi terhadap kontrak subscription kita?" → Economic impact analysis

📋 **Complex Natural Language Queries (Full RAG with Mistral):**
• "Temukan kontrak yang memiliki klausul force majeure dan jelaskan implikasinya"
• "Identifikasi vendor yang sering terlambat delivery dan berikan solusi"
• "Analisis trend harga kontrak IT selama 2 tahun terakhir dan prediksi 2026"
• "Bandingkan syarat pembayaran kontrak ATS vs JSL, mana yang lebih menguntungkan?"
• "Evaluasi risiko kontrak yang akan expire dalam 6 bulan dan prioritaskan renewal"

🔍 **Document Analysis & Insights (Mistral + Vector Search):**
• "Cari kontrak yang memiliki penalty clause tinggi dan jelaskan reasoningnya"
• "Identifikasi best practices dari kontrak dengan performance terbaik"
• "Analisis kontrak vendor baru vs established vendor, apa perbedaan signifikannya?"
• "Temukan inkonsistensi dalam terms & conditions antar kontrak sejenis"

💡 **LLM Intelligence Features:**
• **Natural Language Processing** - Understands complex business questions
• **Contract Interpretation** - Explains legal and business implications
• **Pattern Recognition** - Identifies trends and anomalies
• **Comparative Analysis** - Compares contracts, vendors, categories
• **Risk Assessment** - Evaluates business and compliance risks
• **Recommendation Engine** - Suggests actions based on data analysis

🎯 **Examples That Use Mistral's Full Power:**
• "Mengapa kontrak dengan vendor X lebih mahal dari vendor Y untuk service yang sama?"
• "Bagaimana cara mengoptimalkan nego kontrak berdasarkan historical data kita?"
• "Identifikasi red flags dalam kontrak yang baru ditandatangani"
• "Berikan insight bisnis dari trend kontrak subscription vs one-time purchase"

⚠️ **Note:** Simple data queries use direct database access for accuracy, while complex analysis and interpretation leverage Mistral's language understanding capabilities."""

            return ChatResponse(
                answer=help_answer,
                sources=[{
                    "contract_number": "LLM_GUIDE",
                    "contract_name": "Mistral LLM Usage Guide for Contract Management",
                    "vendor": "AI System",
                    "contract_type": "LLM Documentation",
                    "section_type": "llm_capabilities",
                    "similarity": 1.0,
                    "excerpt": "Comprehensive guide to Mistral LLM capabilities in contract management",
                    "metadata": {
                        "help_type": "mistral_examples",
                        "llm_features": ["interpretation", "analysis", "recommendations", "pattern_recognition", "risk_assessment"],
                        "query_types": ["direct_db", "llm_enhanced", "full_rag"]
                    }
                }],
                session_id=request.session_id,
                confidence=1.0
            )
        
        # Handle strategic business intelligence queries - use full RAG with LLM analysis
        if intent['type'] == 'strategic_analysis':
            # For strategic questions, we want to use the full RAG pipeline
            # This allows the LLM to analyze real contract data and provide insights
            print(f"Processing strategic query with full RAG: {request.question}")
            # Continue to the full RAG processing below
        
        # Handle direct database queries for specific contract information (but not strategic analysis)
        # COMMENTED OUT: Direct database queries disabled - all queries now go through RAG pipeline
        # if intent['requires_db_query'] and intent['type'] != 'strategic_analysis':
        #     if intent['type'] == 'contract_lookup' and intent['contract_number']:
        #         # First, try to get the best single match
        #         contract = await contract_query.get_contract_by_number(intent['contract_number'])
        #         
        #         # Also check for multiple matches
        #         all_matches = await contract_query.get_contracts_containing_number(intent['contract_number'])
        #         
        #         if contract and len(all_matches) == 1:
        #             # Single contract found - show detailed info
        #             formatted_info = contract_query.format_contract_info(contract)
        #             
        #             # Enhanced response with additional context
        #             enhanced_answer = f"{formatted_info}\n\n💡 **Tip:** Anda dapat bertanya lebih lanjut tentang kontrak ini, seperti 'Apa kewajiban vendor?' atau 'Kapan kontrak ini berakhir?'"
        #             
        #             return ChatResponse(
        #                 answer=enhanced_answer,
        #                 sources=[{
        #                     "contract_number": contract.get('contract_number', 'N/A'),
        #                     "contract_name": contract.get('contract_name', 'Unknown'),
        #                     "vendor": contract.get('vendor', 'N/A'),
        #                     "contract_type": contract.get('contract_type', 'N/A'),
        #                     "section_type": "database_query",
        #                     "similarity": 1.0,
        #                     "excerpt": f"Data kontrak dari database: {contract.get('contract_name', 'Unknown')}",
        #                     "metadata": {
        #                         "query_type": "direct_lookup",
        #                         "response_time": "fast",
        #                         "data_source": "contracts_table"
        #                     }
        #                 }],
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #         
        #         elif len(all_matches) > 1:
        #             # Multiple contracts found - show all matches
        #             contract_list = "\n\n".join([
        #                 f"🔹 **{contract.get('contract_name', 'Unknown')}** ({contract.get('contract_number', 'N/A')})\n"
        #                 f"   - Vendor: {contract.get('vendor', 'N/A')}\n"
        #                 f"   - Jenis: {contract.get('contract_type', 'N/A')} | Kategori: {contract.get('category', 'N/A')}\n"
        #                 f"   - Nilai: ATS Rp {contract.get('ats_amount', 0):,.0f}, JSL Rp {contract.get('jsl_amount', 0):,.0f}"
        #                 for contract in all_matches[:10]  # Limit to 10 contracts
        #             ])
        #             
        #             total_value = sum(c.get('ats_amount', 0) + c.get('jsl_amount', 0) + c.get('subscription_amount', 0) for c in all_matches)
        #             
        #             answer = f"""🔍 **Semua kontrak yang mengandung '{intent['contract_number']}':**
        # 
        # 📊 **Ringkasan:**
        # - **Total Ditemukan:** {len(all_matches)} kontrak
        # - **Total Nilai:** Rp {total_value:,.0f}
        # 
        # 📋 **Daftar Kontrak:**
        # 
        # {contract_list}"""
        #             
        #             if len(all_matches) > 10:
        #                 answer += f"\n\n📝 *Menampilkan 10 dari {len(all_matches)} kontrak yang ditemukan. Gunakan nomor kontrak lengkap untuk melihat detail spesifik.*"
        #             
        #             sources = [{
        #                 "contract_number": contract.get('contract_number', 'N/A'),
        #                 "contract_name": contract.get('contract_name', 'Unknown'),
        #                 "vendor": contract.get('vendor', 'N/A'),
        #                 "contract_type": contract.get('contract_type', 'N/A'),
        #                 "section_type": "database_query",
        #                 "similarity": 0.9,
        #                 "excerpt": f"Kontrak mengandung {intent['contract_number']}",
        #                 "metadata": {
        #                     "query_type": "multiple_matches",
        #                     "total_matches": len(all_matches),
        #                     "total_value": total_value
        #                 }
        #             } for contract in all_matches[:5]]
        #             
        #             return ChatResponse(
        #                 answer=answer,
        #                 sources=sources,
        #                 session_id=request.session_id,
        #                 confidence=0.9
        #             )
        #         
        #         else:
        #             # Enhanced "not found" response with suggestions
        #             similar_suggestions = await contract_query.get_similar_contract_numbers(intent['contract_number'])
        #             suggestion_text = ""
        #             if similar_suggestions:
        #                 suggestion_text = f"\n\n🔍 **Mungkin yang Anda maksud:**\n" + "\n".join([f"• {s}" for s in similar_suggestions[:3]])
        #             
        #             return ChatResponse(
        #                 answer=f"Maaf, saya tidak menemukan kontrak dengan nomor '{intent['contract_number']}' dalam database.{suggestion_text}",
        #                 sources=[],
        #                 session_id=request.session_id,
        #                 confidence=0.0
        #             )
        #     
        #     elif intent['type'] == 'vendor_lookup' and intent['vendor_name']:
        #         # Enhanced vendor contract lookup
        #         contracts = await contract_query.get_contracts_by_vendor(intent['vendor_name'])
        #         if contracts:
        #             # Calculate totals
        #             total_ats = sum(contract.get('ats_amount', 0) for contract in contracts)
        #             total_jsl = sum(contract.get('jsl_amount', 0) for contract in contracts)
        #             total_subscription = sum(contract.get('subscription_amount', 0) for contract in contracts)
        #             
        #             contract_list = "\n\n".join([
        #                 f"🔹 **{contract.get('contract_name', 'Unknown')}** (Nomor: {contract.get('contract_number', 'N/A')})\n"
        #                 f"   - Jenis: {contract.get('contract_type', 'N/A')} | Kategori: {contract.get('category', 'N/A')}\n"
        #                 f"   - Periode: {contract.get('start_date', 'N/A')} s/d {contract.get('end_date', 'N/A')}\n"
        #                 f"   - Nilai: ATS Rp {contract.get('ats_amount', 0):,.0f}, JSL Rp {contract.get('jsl_amount', 0):,.0f}"
        #                 for contract in contracts[:5]  # Limit to 5 contracts
        #             ])
        #             
        #             # Enhanced summary with totals
        #             summary = f"""
        # 📋 **Kontrak dengan vendor '{intent['vendor_name']}':**
        # 
        # 📊 **Ringkasan:**
        # - Total Kontrak: {len(contracts)}
        # - Total Nilai ATS: Rp {total_ats:,.0f}
        # - Total Nilai JSL: Rp {total_jsl:,.0f}
        # - Total Subscription: Rp {total_subscription:,.0f}
        # - **Grand Total: Rp {total_ats + total_jsl + total_subscription:,.0f}**
        # 
        # 📋 **Detail Kontrak:**
        # 
        # {contract_list}"""
        #             
        #             if len(contracts) > 5:
        #                 summary += f"\n\n📝 *Menampilkan 5 dari {len(contracts)} kontrak yang ditemukan.*"
        #             
        #             sources = [{
        #                 "contract_number": contract.get('contract_number', 'N/A'),
        #                 "contract_name": contract.get('contract_name', 'Unknown'),
        #                 "vendor": contract.get('vendor', 'N/A'),
        #                 "contract_type": contract.get('contract_type', 'N/A'),
        #                 "section_type": "database_query",
        #                 "similarity": 1.0,
        #                 "excerpt": f"Kontrak vendor {intent['vendor_name']}",
        #                 "metadata": {
        #                     "total_value": total_ats + total_jsl + total_subscription,
        #                     "contract_count": len(contracts)
        #                 }
        #             } for contract in contracts[:3]]
        #             
        #             return ChatResponse(
        #                 answer=summary,
        #                 sources=sources,
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #         else:
        #             return ChatResponse(
        #                 answer=f"Maaf, saya tidak menemukan kontrak dengan vendor '{intent['vendor_name']}' dalam database.\n\n💡 **Tip:** Coba gunakan nama lengkap vendor atau bagian dari nama vendor.",
        #                 sources=[],
        #                 session_id=request.session_id,
        #                 confidence=0.0
        #             )
        #     
        #     elif intent['type'] == 'expiring_contracts':
        #         # Expiring contracts lookup
        #         contracts = await contract_query.get_expiring_contracts(90)  # 90 days
        #         if contracts:
        #             contract_list = "\n\n".join([
        #                 f"🔹 **{contract.get('contract_name', 'Unknown')}** (Nomor: {contract.get('contract_number', 'N/A')})\n"
        #                 f"   - Vendor: {contract.get('vendor', 'N/A')}\n"
        #                 f"   - Berakhir: {contract.get('end_date', 'N/A')}\n"
        #                 f"   - Nilai: ATS Rp {contract.get('ats_amount', 0):,.0f}, JSL Rp {contract.get('jsl_amount', 0):,.0f}"
        #                 for contract in contracts[:5]
        #             ])
        #             
        #             answer = f"⚠️ **Kontrak yang akan berakhir dalam 90 hari:**\n\n{contract_list}"
        #             
        #             sources = [{
        #                 "contract_number": contract.get('contract_number', 'N/A'),
        #                 "contract_name": contract.get('contract_name', 'Unknown'),
        #                 "vendor": contract.get('vendor', 'N/A'),
        #                 "contract_type": contract.get('contract_type', 'N/A'),
        #                 "section_type": "database_query",
        #                 "similarity": 1.0,
        #                 "excerpt": f"Kontrak berakhir {contract.get('end_date', 'N/A')}"
        #             } for contract in contracts[:3]]
        #             
        #             return ChatResponse(
        #                 answer=answer,
        #                 sources=sources,
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #         else:
        #             return ChatResponse(
        #                 answer="Tidak ada kontrak yang akan berakhir dalam 90 hari ke depan.",
        #                 sources=[],
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #     
        #     elif intent['type'] == 'analytics':
        #         # Handle analytics queries
        #         analytics_type = intent.get('analytics_type', 'overview')
        #         
        #         if analytics_type == 'time_based':
        #             # Handle time-based analytics (like "how many contracts this year")
        #             analytics_data = await contract_query.get_time_based_analytics("this_year")
        #             summary = analytics_data.get('summary', {})
        #             monthly = analytics_data.get('monthly_breakdown', [])
        #             categories = analytics_data.get('category_breakdown', [])
        #             
        #             # Format the response
        #             answer = f"""📊 **Analisis Kontrak Tahun {analytics_data.get('period', '2025')}:**
        # 
        # 📈 **Ringkasan:**
        # - **Total Kontrak:** {summary.get('total_contracts', 0)} kontrak
        # - **Total Nilai:** Rp {summary.get('total_value', 0):,.0f}
        # - **Rata-rata Nilai:** Rp {summary.get('avg_value', 0):,.0f}
        # 
        # 📅 **Breakdown per Bulan:**"""
        #             
        #             month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        #             for month_data in monthly:
        #                 month_idx = int(month_data.get('month', 1)) - 1
        #                 month_name = month_names[month_idx] if month_idx < 12 else f"Month {month_data.get('month')}"
        #                 answer += f"\n- **{month_name}:** {month_data.get('contract_count', 0)} kontrak (Rp {month_data.get('total_value', 0):,.0f})"
        #             
        #             if categories:
        #                 answer += f"\n\n🏷️ **Top Kategori:**"
        #                 for cat in categories[:5]:
        #                     answer += f"\n- **{cat.get('category', 'Unknown')}:** {cat.get('contract_count', 0)} kontrak (Rp {cat.get('total_value', 0):,.0f})"
        #             
        #             return ChatResponse(
        #                 answer=answer,
        #                 sources=[{
        #                     "contract_number": "ANALYTICS",
        #                     "contract_name": f"Time-based Analytics for {analytics_data.get('period', '2025')}",
        #                     "vendor": "System Analytics",
        #                     "contract_type": "Analytics",
        #                     "section_type": "database_analytics",
        #                     "similarity": 1.0,
        #                     "excerpt": f"Time-based contract analytics for {analytics_data.get('period', '2025')}",
        #                     "metadata": {
        #                         "analytics_type": "time_based",
        #                         "total_contracts": summary.get('total_contracts', 0),
        #                         "total_value": summary.get('total_value', 0)
        #                     }
        #                 }],
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #         
        #         elif analytics_type == 'overview':
        #             # Handle general analytics
        #             analytics_data = await contract_query.get_contract_overview()
        #             
        #             answer = f"""📊 **Ringkasan Kontrak:**
        # 
        # 📈 **Total:**
        # - **Kontrak:** {analytics_data.get('total_contracts', 0)} kontrak
        # - **Nilai Total:** Rp {analytics_data.get('grand_total', 0):,.0f}
        # 
        # 🏷️ **Per Kategori:**"""
        #             
        #             for cat in analytics_data.get('by_category', [])[:5]:
        #                 answer += f"\n- **{cat.get('category', 'Unknown')}:** {cat.get('count', 0)} kontrak (Rp {cat.get('total_value', 0):,.0f})"
        #             
        #             return ChatResponse(
        #                 answer=answer,
        #                 sources=[{
        #                     "contract_number": "ANALYTICS",
        #                     "contract_name": "Contract Overview Analytics",
        #                     "vendor": "System Analytics",
        #                     "contract_type": "Analytics", 
        #                     "section_type": "database_analytics",
        #                     "similarity": 1.0,
        #                     "excerpt": "General contract overview analytics",
        #                     "metadata": analytics_data
        #                 }],
        #                 session_id=request.session_id,
        #                 confidence=1.0
        #             )
        #         
        #         elif analytics_type == 'predictive':
        #             # Handle predictive analytics for next year
        #             predictive_data = await contract_query.get_predictive_analytics(2025)
        #             current = predictive_data.get('current_summary', {})
        #             predicted = predictive_data.get('predicted_summary', {})
        #             monthly = predictive_data.get('monthly_predictions', [])
        #             categories = predictive_data.get('category_predictions', [])
        #             
        #             # Format the response
        #             answer = f"""🔮 **Analisis Prediktif Pengeluaran Tahun {predictive_data.get('prediction_year', '2026')}:**
        # 
        # 📊 **Proyeksi berdasarkan Data {predictive_data.get('base_year', '2025')}:**
        # 
        # 📈 **Perbandingan Tahun:**
        # - **{predictive_data.get('base_year', '2025')}:** {current.get('total_contracts', 0)} kontrak (Rp {current.get('total_value', 0):,.0f})
        # - **{predictive_data.get('prediction_year', '2026')} (Proyeksi):** {predicted.get('total_contracts', 0)} kontrak (Rp {predicted.get('total_value', 0):,.0f})
        # - **Proyeksi Pertumbuhan:** Rp {predicted.get('projected_growth', 0):,.0f} ({((predicted.get('growth_factor', 1) - 1) * 100):.0f}%)
        # 
        # 📅 **Proyeksi Pengeluaran Bulanan {predictive_data.get('prediction_year', '2026')}:**"""
        #             
        #             for month_data in monthly:
        #                 answer += f"\n- **{month_data.get('month_name', 'Unknown')}:** {month_data.get('predicted_count', 0)} kontrak (Rp {month_data.get('predicted_value', 0):,.0f})"
        #             
        #             if categories:
        #                 answer += f"\n\n🏷️ **Proyeksi per Kategori:**"
        #                 for cat in categories[:5]:
        #                     growth = cat.get('growth_amount', 0)
        #                     answer += f"\n- **{cat.get('category', 'Unknown')}:** {cat.get('predicted_count', 0)} kontrak (Rp {cat.get('predicted_value', 0):,.0f}) [+Rp {growth:,.0f}]"
        #             
        #             answer += f"\n\n📋 **Metodologi:** {predictive_data.get('methodology', 'Statistical projection')}"
        #             answer += f"\n\n⚠️ **Catatan:** Proyeksi ini berdasarkan tren historical dan dapat berubah sesuai kondisi bisnis."
        #             
        #             return ChatResponse(
        #                 answer=answer,
        #                 sources=[{
        #                     "contract_number": "PREDICTION",
        #                     "contract_name": f"Predictive Analytics for {predictive_data.get('prediction_year', '2026')}",
        #                     "vendor": "AI Prediction System",
        #                     "contract_type": "Predictive Analytics",
        #                     "section_type": "predictive_analytics",
        #                     "similarity": 1.0,
        #                     "excerpt": f"Next year expense projection based on {predictive_data.get('base_year', '2025')} data",
        #                     "metadata": {
        #                         "prediction_type": "expense_forecast",
        #                         "base_year": predictive_data.get('base_year', '2025'),
        #                         "prediction_year": predictive_data.get('prediction_year', '2026'),
        #                         "growth_factor": predicted.get('growth_factor', 1),
        #                         "projected_value": predicted.get('total_value', 0)
        #                     }
        #                 }],
        #                 session_id=request.session_id,
        #                 confidence=0.85
        #             )
        
        # Enhanced fallback to RAG-based search for general questions
        embedder = EmbedderService()
        question_embedding = await embedder.embed_text(request.question)
        
        # Search for relevant documents with improved filtering
        vector_store = VectorStore()
        similar_docs = await vector_store.search_similar(
            embedding=question_embedding,
            limit=request.max_results,
            contract_id=request.contract_id
        )
        
        # Enhanced database search fallback with better term extraction
        if not similar_docs:
            # Extract meaningful search terms (filter out common words)
            stop_words = {'apa', 'yang', 'adalah', 'dari', 'untuk', 'dan', 'atau', 'dengan', 'pada', 'di', 'ke', 'dalam', 'tentang', 'what', 'is', 'are', 'the', 'of', 'for', 'and', 'or', 'with', 'in', 'to', 'about'}
            search_terms = [term.lower() for term in request.question.split() if len(term) > 3 and term.lower() not in stop_words]
            
            for term in search_terms:
                contracts = await contract_query.search_contracts(term)
                if contracts:
                    # Enhanced response with multiple contracts if found
                    if len(contracts) == 1:
                        contract = contracts[0]
                        formatted_info = contract_query.format_contract_info(contract)
                        answer = f"Berdasarkan pencarian database untuk '{term}', saya menemukan:\n\n{formatted_info}"
                    else:
                        # Multiple contracts found - provide summary
                        contract_summaries = []
                        for contract in contracts[:3]:  # Limit to 3 for readability
                            summary = f"🔹 **{contract.get('contract_name', 'Unknown')}** ({contract.get('contract_number', 'N/A')})\n   Vendor: {contract.get('vendor', 'N/A')} | Nilai: Rp {contract.get('ats_amount', 0) + contract.get('jsl_amount', 0) + contract.get('subscription_amount', 0):,.0f}"
                            contract_summaries.append(summary)
                        
                        answer = f"Berdasarkan pencarian database untuk '{term}', saya menemukan {len(contracts)} kontrak:\n\n" + "\n\n".join(contract_summaries)
                        if len(contracts) > 3:
                            answer += f"\n\n📝 *Menampilkan 3 dari {len(contracts)} kontrak yang ditemukan. Coba pertanyaan yang lebih spesifik untuk hasil yang lebih tepat.*"
                    
                    sources = [{
                        "contract_number": contract.get('contract_number', 'N/A'),
                        "contract_name": contract.get('contract_name', 'Unknown'),
                        "vendor": contract.get('vendor', 'N/A'),
                        "contract_type": contract.get('contract_type', 'N/A'),
                        "section_type": "database_search",
                        "similarity": 0.8,
                        "excerpt": f"Hasil pencarian database untuk: {term}",
                        "metadata": {
                            "search_term": term,
                            "total_results": len(contracts)
                        }
                    } for contract in contracts[:3]]
                    
                    return ChatResponse(
                        answer=answer,
                        sources=sources,
                        session_id=request.session_id,
                        confidence=0.8
                    )
            
            # For strategic queries, even if no specific documents found, 
            # let the LLM provide general business insights
            if intent['type'] == 'strategic_analysis':
                ollama_service = OllamaService()
                
                # Create a strategic analysis prompt with general business knowledge
                strategic_prompt = f"""You are a strategic business consultant specializing in contract management and vendor negotiations. 

The user asked: "{request.question}"

Please provide strategic insights and recommendations based on general business best practices and contract management principles. Focus on:
- Strategic analysis and recommendations
- Best practices in contract negotiation
- Vendor relationship management
- Cost optimization strategies
- Risk management considerations

Provide a comprehensive answer in Indonesian that demonstrates your expertise in business strategy and contract management."""
                
                try:
                    strategic_answer = await ollama_service.generate_chat_response(strategic_prompt)
                    
                    return ChatResponse(
                        answer=strategic_answer,
                        sources=[{
                            "content": "Strategic Business Intelligence Analysis",
                            "vendor": "Mistral LLM",
                            "contract_type": "Strategic Consultation",
                            "section_type": "business_intelligence",
                            "similarity": 1.0,
                            "excerpt": "AI-powered strategic analysis based on business best practices",
                            "metadata": {
                                "analysis_type": "strategic_consultation",
                                "knowledge_source": "business_expertise",
                                "llm_provider": "mistral"
                            }
                        }],
                        session_id=request.session_id,
                        confidence=0.9
                    )
                except Exception as e:
                    print(f"Strategic LLM processing failed: {e}")
                    # Fallback to general response if LLM fails
            
            # Enhanced "no results" response with suggestions for non-strategic queries
            return ChatResponse(
                answer="""Maaf, saya tidak menemukan informasi yang relevan dengan pertanyaan Anda dalam database kontrak.

💡 **Saran untuk pertanyaan yang lebih baik:**
• Gunakan nomor kontrak spesifik (contoh: "CN-2024-012")
• Sebutkan nama vendor (contoh: "PT Teknologi Nusantara")
• Gunakan kata kunci seperti "kategori IT", "kontrak berakhir", "nilai kontrak"
• Tanyakan tentang hal spesifik seperti "pembayaran", "periode", "vendor"

🔍 **Contoh pertanyaan:**
• "Kontrak apa saja dari vendor ABC?"
• "Berapa nilai total kontrak IT?"
• "Kontrak mana yang akan berakhir bulan ini?"
                """,
                sources=[],
                session_id=request.session_id,
                confidence=0.0
            )
        
        # Build context from similar documents (existing RAG logic)
        context_parts = []
        for doc in similar_docs:
            context_part = f"""
Dokumen: {doc.get('contract_name', 'Unknown')} ({doc.get('contract_number', 'N/A')})
Vendor: {doc.get('vendor', 'N/A')}
Jenis: {doc.get('contract_type', 'N/A')}
Konten: {doc['text']}
"""
            context_parts.append(context_part)
        
        context = "\n\n".join(context_parts)
        
        # Generate answer using LLM
        ollama_service = OllamaService()
        prompt = PromptTemplates.rag_chat_prompt(request.question, context)
        answer = await ollama_service.generate_chat_response(prompt)
        
        # Calculate average confidence from similarity scores
        avg_confidence = sum(doc.get('similarity', 0) for doc in similar_docs) / len(similar_docs)
        
        # Prepare sources
        sources = [
            {
                "contract_number": doc.get('contract_number', 'N/A'),
                "contract_name": doc.get('contract_name', 'Unknown'),
                "vendor": doc.get('vendor', 'N/A'),
                "contract_type": doc.get('contract_type', 'N/A'),
                "section_type": doc.get('section_type', 'content'),
                "similarity": round(doc.get('similarity', 0), 3),
                "excerpt": doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text']
            }
            for doc in similar_docs
        ]
        
        return ChatResponse(
            answer=answer,
            sources=sources,
            session_id=request.session_id,
            confidence=round(avg_confidence, 3)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

@router.post("/search")
async def search_documents(request: SearchRequest):
    """Search documents by semantic similarity"""
    try:
        embedder = EmbedderService()
        vector_store = VectorStore()
        
        query_embedding = await embedder.embed_text(request.query)
        results = await vector_store.search_similar(
            embedding=query_embedding, 
            limit=request.limit,
            contract_id=request.contract_id
        )
        
        return {
            "query": request.query,
            "total_results": len(results),
            "results": [
                {
                    "contract_number": result.get('contract_number', 'N/A'),
                    "contract_name": result.get('contract_name', 'Unknown'),
                    "vendor": result.get('vendor', 'N/A'),
                    "section_type": result.get('section_type', 'content'),
                    "similarity": round(result.get('similarity', 0), 3),
                    "text": result['text'],
                    "contract_id": result.get('contract_id')
                }
                for result in results
            ]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.get("/contract-chunks/{contract_id}")
async def get_contract_chunks(contract_id: int):
    """Get all text chunks for a specific contract"""
    try:
        vector_store = VectorStore()
        chunks = await vector_store.get_contract_chunks(contract_id)
        
        return {
            "contract_id": contract_id,
            "total_chunks": len(chunks),
            "chunks": chunks
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve chunks: {str(e)}")

@router.post("/analyze-contracts")
async def analyze_contracts(analysis_type: str = "general", contract_ids: Optional[List[int]] = None):
    """Analyze contracts based on type"""
    try:
        vector_store = VectorStore()
        
        # Get contract information for analysis
        if contract_ids:
            # Analyze specific contracts
            contracts_data = []
            for contract_id in contract_ids:
                chunks = await vector_store.get_contract_chunks(contract_id)
                if chunks:
                    combined_text = " ".join([chunk['text'] for chunk in chunks])
                    contracts_data.append(f"Contract ID {contract_id}: {combined_text[:500]}...")
        else:
            # General analysis - use search to get representative documents
            embedder = EmbedderService()
            analysis_query = f"analisis {analysis_type} kontrak"
            query_embedding = await embedder.embed_text(analysis_query)
            
            similar_docs = await vector_store.search_similar(
                embedding=query_embedding,
                limit=10
            )
            
            contracts_data = [
                f"Contract {doc.get('contract_number', 'N/A')}: {doc['text'][:300]}..."
                for doc in similar_docs
            ]
        
        if not contracts_data:
            raise HTTPException(status_code=404, detail="No contract data found for analysis")
        
        # Generate analysis using LLM
        ollama_service = OllamaService()
        contracts_context = "\n\n".join(contracts_data)
        prompt = PromptTemplates.contract_analysis_prompt(contracts_context, analysis_type)
        analysis_result = await ollama_service.generate_chat_response(prompt)
        
        return {
            "analysis_type": analysis_type,
            "contracts_analyzed": len(contracts_data),
            "analysis": analysis_result
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@router.get("/suggestions")
async def get_chat_suggestions():
    """Get suggested questions for chat"""
    return {
        "suggestions": [
            "Tampilkan kontrak yang akan berakhir dalam 3 bulan ke depan",
            "Siapa vendor dengan kontrak terbanyak?",
            "Berapa total nilai kontrak dari PT Teknologi Nusantara?",
            "Kontrak apa saja yang masuk kategori IT?",
            "Bandingkan kontrak software vs hardware",
            "Tampilkan kontrak dengan nilai terbesar",
            "Kontrak mana yang memerlukan perpanjangan?",
            "Analisis pola pembayaran kontrak subscription"
        ]
    }

@router.post("/analytics")
async def get_contract_analytics(analysis_type: str = "overview", filters: Optional[dict] = None):
    """Advanced contract analytics with various analysis types"""
    try:
        contract_query = ContractQueryService()
        
        analytics_result = {}
        
        if analysis_type == "overview":
            # General overview analytics
            analytics_result = await contract_query.get_contract_overview()
            
        elif analysis_type == "vendor_analysis":
            # Vendor performance analysis
            analytics_result = await contract_query.get_vendor_analytics(filters)
            
        elif analysis_type == "financial_analysis":
            # Financial trends and analysis
            analytics_result = await contract_query.get_financial_analytics(filters)
            
        elif analysis_type == "expiry_analysis":
            # Contract expiry analysis
            analytics_result = await contract_query.get_expiry_analytics(filters)
            
        elif analysis_type == "category_analysis":
            # Category-based analysis
            analytics_result = await contract_query.get_category_analytics(filters)
        
        else:
            raise HTTPException(status_code=400, detail="Invalid analysis type")
        
        return {
            "analysis_type": analysis_type,
            "filters": filters,
            "timestamp": "2025-08-01T00:00:00Z",
            "data": analytics_result
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analytics failed: {str(e)}")

@router.post("/smart-suggestions")
async def get_smart_suggestions(context: str = ""):
    """Get context-aware smart suggestions based on user's current conversation"""
    try:
        contract_query = ContractQueryService()
        
        # Analyze context to provide relevant suggestions
        suggestions = []
        
        if "kontrak" in context.lower() and any(char.isdigit() for char in context):
            # User mentioned a contract, suggest related queries
            suggestions.extend([
                "Apa saja kewajiban vendor dalam kontrak ini?",
                "Kapan kontrak ini akan berakhir?",
                "Berapa nilai total kontrak ini?",
                "Siapa PIC untuk kontrak ini?"
            ])
        
        if "vendor" in context.lower():
            # User asking about vendors
            suggestions.extend([
                "Tampilkan semua kontrak dari vendor ini",
                "Berapa total nilai kontrak vendor ini?",
                "Kontrak vendor mana yang akan berakhir tahun ini?",
                "Bandingkan performa vendor ini dengan yang lain"
            ])
        
        if not suggestions:
            # Default suggestions
            suggestions = [
                "Kontrak apa saja yang akan berakhir bulan ini?",
                "Vendor mana yang memiliki kontrak terbanyak?",
                "Berapa total nilai kontrak kategori IT?",
                "Tampilkan 5 kontrak dengan nilai terbesar",
                "Analisis tren pembayaran kontrak tahun ini"
            ]
        
        return {
            "context": context,
            "suggestions": suggestions[:5],  # Limit to 5 suggestions
            "timestamp": "2025-08-01T00:00:00Z"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Smart suggestions failed: {str(e)}")
