import asyncpg
import re
from typing import List, Dict, Any, Optional
from ..config import settings

class ContractQueryService:
    def __init__(self):
        self.pool = None
        self.connection_string = settings.postgres_url
    
    async def init_pool(self):
        """Initialize connection pool"""
        if not self.pool:
            self.pool = await asyncpg.create_pool(
                self.connection_string,
                min_size=1,
                max_size=10
            )
    
    async def close_pool(self):
        """Close connection pool"""
        if self.pool:
            await self.pool.close()
    
    def extract_contract_number(self, question: str) -> Optional[str]:
        """Extract contract number from question"""
        # Look for specific contract number patterns first
        patterns = [
            # Most specific patterns first to avoid partial matches
            r'(\d{4}/[A-Za-z]{3,}/[A-Za-z\.]{4,}/\d{4})',  # Pattern like 0001/AAA/SSS.DDDD.ABCD/2024
            r'(?:contract|kontrak|number|nomor)\s+([A-Za-z]{2,4}[-/]\d{4}[-/]\d{3,4})',  # "contract CN-2024-001"
            r'(?:contract|kontrak|number|nomor)\s+([A-Za-z]{2,4}[-/]\d{4})',  # "contract CN-2024"
            r'(?:contract|kontrak|number|nomor)\s+([A-Za-z]{2,4}[-/]\d{1,5})',  # "contract CN-123"
            r'(?:contract|kontrak|number|nomor)\s+(\d{3,})',  # "contract 123", "number 456"
            r'([A-Za-z]{2,4}[-/]\d{4}[-/]\d{3,4})',  # Full pattern like CN-2024-001, ABC-2024-123
            r'([A-Za-z]{2,4}[-/]\d{4})',  # Partial pattern like CN-2024
            r'([A-Za-z]{2,4}[-/]\d{1,5})',  # Pattern like CN-123, ABC-1234
        ]
        
        question_lower = question.lower()
        for pattern in patterns:
            match = re.search(pattern, question_lower, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def extract_vendor_name(self, question: str) -> Optional[str]:
        """Extract vendor name from question with improved filtering"""
        # Skip if question contains strategic/analysis keywords
        strategic_keywords = ['strategi', 'strategy', 'nego', 'negotiation', 'rekomendasi', 'recommendation', 
                             'analisis', 'analysis', 'berdasarkan', 'based on', 'bagaimana', 'how to',
                             'mengapa', 'why', 'bandingkan', 'compare', 'optimasi', 'optimize']
        
        question_lower = question.lower()
        if any(keyword in question_lower for keyword in strategic_keywords):
            return None
        
        # Look for patterns like "vendor ABC", "dari PT XYZ", etc.
        # But exclude generic category terms
        patterns = [
            r'(?:vendor|supplier|pemasok|dari)\s+(PT\s+[A-Za-z\s]+)(?:\s|$)',  # PT Company names
            r'(?:vendor|supplier|pemasok|dari)\s+(CV\s+[A-Za-z\s]+)(?:\s|$)',  # CV Company names
            r'(?:kontrak|contracts?)\s+(?:dari|by|with)\s+(PT\s+[A-Za-z\s]+)(?:\s|$)',  # "kontrak dari PT ABC"
            r'(?:dengan|dari)\s+(PT\s+[A-Za-z\s]+)',
            r'(?:dengan|dari)\s+(CV\s+[A-Za-z\s]+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    async def get_contract_by_number(self, contract_number: str) -> Optional[Dict[str, Any]]:
        """Get contract details by contract number with intelligent matching"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Clean the contract number
            clean_number = contract_number.strip().upper()
            
            # Try exact match first
            query = """
                SELECT * FROM contracts 
                WHERE UPPER(contract_number) = $1 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            
            result = await conn.fetchrow(query, clean_number)
            if result:
                return dict(result)
            
            # Try common prefixed versions for short numbers like "007"
            if len(clean_number) <= 5 and clean_number.isdigit():
                # Try CN-XXX format with various padding
                prefixed_versions = [
                    f"CN-{clean_number}",  # CN-7
                    f"CN-{clean_number.zfill(3)}",  # CN-007
                    f"CN-{clean_number.zfill(4)}",  # CN-0007
                    f"CN-2024-{clean_number.zfill(3)}"  # CN-2024-007
                ]
                
                for version in prefixed_versions:
                    result = await conn.fetchrow(query, version)
                    if result:
                        return dict(result)
            
            # For formatted contract numbers, try partial matching more carefully
            # Only if the original input looks like a partial contract number
            if '-' in clean_number or len(clean_number) > 5:
                query = """
                    SELECT * FROM contracts 
                    WHERE UPPER(contract_number) LIKE $1 OR UPPER(contract_number) LIKE $2
                    ORDER BY created_at DESC 
                    LIMIT 1
                """
                
                start_match = f"{clean_number}%"
                end_match = f"%-{clean_number}"
                
                result = await conn.fetchrow(query, start_match, end_match)
                if result:
                    return dict(result)
                
        return None

    async def get_contracts_containing_number(self, contract_number: str) -> List[Dict[str, Any]]:
        """Get ALL contracts that contain the specified number pattern"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            clean_number = contract_number.strip().upper()
            
            # Search for all contracts containing the number
            query = """
                SELECT * FROM contracts 
                WHERE UPPER(contract_number) LIKE $1
                ORDER BY contract_number ASC
            """
            
            # Use broad pattern matching to find all contracts containing the number
            pattern = f"%{clean_number}%"
            results = await conn.fetch(query, pattern)
            
            return [dict(row) for row in results]
    
    async def get_contracts_by_vendor(self, vendor_name: str) -> List[Dict[str, Any]]:
        """Get contracts by vendor name"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            query = """
                SELECT * FROM contracts 
                WHERE vendor ILIKE $1 
                ORDER BY created_at DESC 
                LIMIT 10
            """
            
            results = await conn.fetch(query, f'%{vendor_name}%')
            return [dict(row) for row in results]
    
    async def search_contracts(self, search_term: str) -> List[Dict[str, Any]]:
        """General search across contracts"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            query = """
                SELECT * FROM contracts 
                WHERE 
                    contract_name ILIKE $1 OR
                    contract_number ILIKE $1 OR
                    vendor ILIKE $1 OR
                    category ILIKE $1 OR
                    sub_category ILIKE $1 OR
                    item ILIKE $1 OR
                    notes ILIKE $1
                ORDER BY created_at DESC 
                LIMIT 10
            """
            
            results = await conn.fetch(query, f'%{search_term}%')
            return [dict(row) for row in results]
    
    async def get_expiring_contracts(self, days: int = 90) -> List[Dict[str, Any]]:
        """Get contracts expiring within specified days"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            query = """
                SELECT * FROM contracts 
                WHERE end_date BETWEEN CURRENT_DATE AND CURRENT_DATE + INTERVAL '%s days'
                ORDER BY end_date ASC
            """ % days
            
            results = await conn.fetch(query)
            return [dict(row) for row in results]
    
    def format_contract_info(self, contract: Dict[str, Any]) -> str:
        """Format contract information for display"""
        if not contract:
            return "Kontrak tidak ditemukan."
        
        info = f"""
📋 **Informasi Kontrak:**

🔢 **Nomor Kontrak:** {contract.get('contract_number', 'N/A')}
📝 **Nama Kontrak:** {contract.get('contract_name', 'N/A')}
🏢 **Vendor:** {contract.get('vendor', 'N/A')}
📊 **Jenis:** {contract.get('contract_type', 'N/A')}
🏷️ **Kategori:** {contract.get('category', 'N/A')}

📅 **Tanggal Kontrak:** {contract.get('contract_date', 'N/A')}
⏰ **Periode:** {contract.get('start_date', 'N/A')} s/d {contract.get('end_date', 'N/A')}

💰 **Nilai Kontrak:**
- ATS: Rp {contract.get('ats_amount', 0):,.0f}
- JSL: Rp {contract.get('jsl_amount', 0):,.0f}
- Subscription: Rp {contract.get('subscription_amount', 0):,.0f}

🏬 **Departemen:** {contract.get('department', 'N/A')}
👤 **PIC User:** {contract.get('pic_user_name', 'N/A')}
👤 **PIC IPM:** {contract.get('pic_ipm_name', 'N/A')}

📄 **Deskripsi:** {contract.get('item', 'N/A')}
📝 **Catatan:** {contract.get('notes', 'N/A')}
        """.strip()
        
        return info
    
    async def get_similar_contract_numbers(self, contract_number: str) -> List[str]:
        """Get similar contract numbers for suggestions when exact match not found"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            clean_number = contract_number.strip().upper()
            similar_numbers = []
            
            # For short numbers like "007", suggest formatted versions that exist
            if len(clean_number) <= 5 and clean_number.isdigit():
                # Look for contracts that might be the formatted version
                prefixed_patterns = [
                    f"CN-{clean_number}%",
                    f"CN-%{clean_number}",
                    f"%-{clean_number}",
                    f"{clean_number}%"
                ]
                
                for pattern in prefixed_patterns:
                    query = """
                        SELECT DISTINCT contract_number FROM contracts 
                        WHERE UPPER(contract_number) LIKE $1 
                        ORDER BY contract_number 
                        LIMIT 3
                    """
                    results = await conn.fetch(query, pattern)
                    similar_numbers.extend([row['contract_number'] for row in results])
            else:
                # For longer/formatted numbers, use edit distance approach
                # Extract pattern parts for similarity matching
                pattern_parts = clean_number.replace('-', ' ').replace('/', ' ').split()
                
                for part in pattern_parts:
                    if len(part) >= 3:  # Only meaningful parts
                        query = """
                            SELECT DISTINCT contract_number FROM contracts 
                            WHERE UPPER(contract_number) LIKE $1 
                            AND UPPER(contract_number) != $2
                            ORDER BY contract_number 
                            LIMIT 3
                        """
                        # Use more specific patterns
                        patterns = [f"{part}%", f"%-{part}", f"%-{part}-%"]
                        for pattern in patterns:
                            results = await conn.fetch(query, pattern, clean_number)
                            similar_numbers.extend([row['contract_number'] for row in results])
            
            # Remove duplicates and return first few
            return list(dict.fromkeys(similar_numbers))[:3]
    
    def analyze_question_intent(self, question: str) -> Dict[str, Any]:
        """Analyze user question to determine intent and extract parameters"""
        question_lower = question.lower()
        
        intent = {
            'type': 'general',  # general, contract_lookup, vendor_lookup, expiring_contracts, analytics, help
            'contract_number': None,
            'vendor_name': None,
            'analytics_type': None,
            'requires_db_query': False
        }
        
        # Check for strategic business intelligence queries FIRST
        strategic_keywords = [
            'strategi', 'strategy', 'rekomendasi', 'recommendation', 'analisis', 'analysis',
            'berdasarkan', 'based on', 'bagaimana', 'how to', 'mengapa', 'why',
            'bandingkan', 'compare', 'optimasi', 'optimization', 'historical data',
            'efektif', 'effective', 'nego', 'negotiation', 'negosiasi'
        ]
        
        if any(keyword in question_lower for keyword in strategic_keywords):
            intent['type'] = 'strategic_analysis'
            intent['requires_db_query'] = False  # Send to LLM for analysis
            return intent
        
        # Check for help/guidance requests
        help_keywords = [
            'what can i ask', 'apa yang bisa', 'help', 'bantuan', 'panduan', 'guide',
            'what can you do', 'apa yang bisa kamu', 'contoh pertanyaan', 'example questions',
            'how to ask', 'cara bertanya', 'what questions', 'pertanyaan apa'
        ]
        
        if any(keyword in question_lower for keyword in help_keywords):
            intent['type'] = 'help'
            intent['requires_db_query'] = False
            return intent
        
        # Check for analytics/count queries
        analytics_keywords = [
            'how many', 'berapa banyak', 'jumlah', 'total', 'count', 'analytics', 'analisis',
            'statistik', 'overview', 'ringkasan', 'summary', 'pengeluaran', 'expenses', 'spending',
            'prediksi', 'forecast', 'proyeksi', 'projection'
        ]
        
        # Check for time-based analytics
        time_keywords = ['this year', 'tahun ini', 'year', 'tahun', 'monthly', 'bulanan', 'quarterly', 'kuartal']
        
        # Check for future/predictive analytics
        future_keywords = ['tahun depan', 'next year', 'prediksi', 'forecast', 'proyeksi', 'projection', 'berdasarkan', 'based on', 'prediksi kontrak']
        
        # Check for category-based analytics
        category_keywords = ['category', 'kategori', 'type', 'jenis', 'vendor', 'supplier']
        
        if any(keyword in question_lower for keyword in analytics_keywords):
            intent['type'] = 'analytics'
            intent['requires_db_query'] = True
            
            # Determine specific analytics type
            if any(keyword in question_lower for keyword in future_keywords):
                intent['analytics_type'] = 'predictive'
            elif any(keyword in question_lower for keyword in time_keywords):
                intent['analytics_type'] = 'time_based'
            elif any(keyword in question_lower for keyword in category_keywords):
                intent['analytics_type'] = 'category_based'
            else:
                intent['analytics_type'] = 'overview'
        
        # Check for contract number queries
        contract_number = self.extract_contract_number(question)
        if contract_number:
            intent['type'] = 'contract_lookup'
            intent['contract_number'] = contract_number
            intent['requires_db_query'] = True
        
        # Check for vendor queries
        vendor_name = self.extract_vendor_name(question)
        if vendor_name and not contract_number:
            intent['type'] = 'vendor_lookup'
            intent['vendor_name'] = vendor_name
            intent['requires_db_query'] = True
        
        # Check for expiring contracts
        if any(keyword in question_lower for keyword in ['expiring', 'berakhir', 'expired', 'habis', 'selesai']):
            intent['type'] = 'expiring_contracts'
            intent['requires_db_query'] = True
        
        return intent
    
    async def get_contract_overview(self) -> Dict[str, Any]:
        """Get general contract overview analytics"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Total contracts
            total_query = "SELECT COUNT(*) as total FROM contracts"
            total_result = await conn.fetchrow(total_query)
            
            # Total values
            value_query = """
                SELECT 
                    SUM(ats_amount) as total_ats,
                    SUM(jsl_amount) as total_jsl,
                    SUM(subscription_amount) as total_subscription
                FROM contracts
            """
            value_result = await conn.fetchrow(value_query)
            
            # By category
            category_query = """
                SELECT category, COUNT(*) as count, SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                GROUP BY category 
                ORDER BY count DESC
            """
            category_results = await conn.fetch(category_query)
            
            # By contract type
            type_query = """
                SELECT contract_type, COUNT(*) as count 
                FROM contracts 
                GROUP BY contract_type 
                ORDER BY count DESC
            """
            type_results = await conn.fetch(type_query)
            
            return {
                "total_contracts": total_result['total'],
                "total_values": {
                    "ats": float(value_result['total_ats'] or 0),
                    "jsl": float(value_result['total_jsl'] or 0),
                    "subscription": float(value_result['total_subscription'] or 0),
                    "grand_total": float((value_result['total_ats'] or 0) + (value_result['total_jsl'] or 0) + (value_result['total_subscription'] or 0))
                },
                "by_category": [dict(row) for row in category_results],
                "by_type": [dict(row) for row in type_results]
            }
    
    async def get_vendor_analytics(self, filters: Optional[Dict] = None) -> Dict[str, Any]:
        """Get vendor performance analytics"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Top vendors by contract count
            vendor_count_query = """
                SELECT vendor, COUNT(*) as contract_count, 
                       SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                GROUP BY vendor 
                ORDER BY contract_count DESC 
                LIMIT 10
            """
            vendor_results = await conn.fetch(vendor_count_query)
            
            # Top vendors by value
            vendor_value_query = """
                SELECT vendor, 
                       SUM(ats_amount + jsl_amount + subscription_amount) as total_value,
                       COUNT(*) as contract_count
                FROM contracts 
                GROUP BY vendor 
                ORDER BY total_value DESC 
                LIMIT 10
            """
            vendor_value_results = await conn.fetch(vendor_value_query)
            
            return {
                "top_vendors_by_count": [dict(row) for row in vendor_results],
                "top_vendors_by_value": [dict(row) for row in vendor_value_results]
            }
    
    async def get_financial_analytics(self, filters: Optional[Dict] = None) -> Dict[str, Any]:
        """Get financial analytics"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Monthly contract values
            monthly_query = """
                SELECT 
                    DATE_TRUNC('month', contract_date) as month,
                    COUNT(*) as contract_count,
                    SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                WHERE contract_date >= CURRENT_DATE - INTERVAL '12 months'
                GROUP BY DATE_TRUNC('month', contract_date)
                ORDER BY month
            """
            monthly_results = await conn.fetch(monthly_query)
            
            # Value distribution
            value_dist_query = """
                SELECT 
                    CASE 
                        WHEN (ats_amount + jsl_amount + subscription_amount) < 10000000 THEN 'Under 10M'
                        WHEN (ats_amount + jsl_amount + subscription_amount) < 50000000 THEN '10M-50M'
                        WHEN (ats_amount + jsl_amount + subscription_amount) < 100000000 THEN '50M-100M'
                        ELSE 'Over 100M'
                    END as value_range,
                    COUNT(*) as contract_count
                FROM contracts
                GROUP BY value_range
                ORDER BY 
                    CASE value_range
                        WHEN 'Under 10M' THEN 1
                        WHEN '10M-50M' THEN 2
                        WHEN '50M-100M' THEN 3
                        WHEN 'Over 100M' THEN 4
                    END
            """
            value_dist_results = await conn.fetch(value_dist_query)
            
            return {
                "monthly_trends": [dict(row) for row in monthly_results],
                "value_distribution": [dict(row) for row in value_dist_results]
            }
    
    async def get_expiry_analytics(self, filters: Optional[Dict] = None) -> Dict[str, Any]:
        """Get contract expiry analytics"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Contracts expiring in next 30, 60, 90 days
            expiry_30_query = """
                SELECT COUNT(*) as count, SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                WHERE end_date BETWEEN CURRENT_DATE AND CURRENT_DATE + INTERVAL '30 days'
            """
            expiry_30 = await conn.fetchrow(expiry_30_query)
            
            expiry_60_query = """
                SELECT COUNT(*) as count, SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                WHERE end_date BETWEEN CURRENT_DATE AND CURRENT_DATE + INTERVAL '60 days'
            """
            expiry_60 = await conn.fetchrow(expiry_60_query)
            
            expiry_90_query = """
                SELECT COUNT(*) as count, SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                FROM contracts 
                WHERE end_date BETWEEN CURRENT_DATE AND CURRENT_DATE + INTERVAL '90 days'
            """
            expiry_90 = await conn.fetchrow(expiry_90_query)
            
            return {
                "expiring_30_days": dict(expiry_30),
                "expiring_60_days": dict(expiry_60),
                "expiring_90_days": dict(expiry_90)
            }
    
    async def get_category_analytics(self, filters: Optional[Dict] = None) -> Dict[str, Any]:
        """Get category-based analytics"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Category breakdown
            category_query = """
                SELECT 
                    category,
                    sub_category,
                    COUNT(*) as contract_count,
                    SUM(ats_amount + jsl_amount + subscription_amount) as total_value,
                    AVG(ats_amount + jsl_amount + subscription_amount) as avg_value
                FROM contracts 
                GROUP BY category, sub_category
                ORDER BY total_value DESC
            """
            category_results = await conn.fetch(category_query)
            
            return {
                "category_breakdown": [dict(row) for row in category_results]
            }

    async def get_time_based_analytics(self, period: str = "this_year") -> Dict[str, Any]:
        """Get time-based analytics for contracts"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            current_year = 2025  # Based on context date
            
            if period == "this_year":
                # Contracts created this year
                year_query = """
                    SELECT 
                        COUNT(*) as total_contracts,
                        SUM(ats_amount + jsl_amount + subscription_amount) as total_value,
                        AVG(ats_amount + jsl_amount + subscription_amount) as avg_value
                    FROM contracts 
                    WHERE EXTRACT(YEAR FROM contract_date) = $1
                """
                year_result = await conn.fetchrow(year_query, current_year)
                
                # Monthly breakdown for this year
                monthly_query = """
                    SELECT 
                        EXTRACT(MONTH FROM contract_date) as month,
                        COUNT(*) as contract_count,
                        SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                    FROM contracts 
                    WHERE EXTRACT(YEAR FROM contract_date) = $1
                    GROUP BY EXTRACT(MONTH FROM contract_date)
                    ORDER BY month
                """
                monthly_results = await conn.fetch(monthly_query, current_year)
                
                # Category breakdown for this year
                category_year_query = """
                    SELECT 
                        category,
                        COUNT(*) as contract_count,
                        SUM(ats_amount + jsl_amount + subscription_amount) as total_value
                    FROM contracts 
                    WHERE EXTRACT(YEAR FROM contract_date) = $1
                    GROUP BY category
                    ORDER BY contract_count DESC
                """
                category_year_results = await conn.fetch(category_year_query, current_year)
                
                return {
                    "period": f"{current_year}",
                    "summary": dict(year_result) if year_result else {"total_contracts": 0, "total_value": 0, "avg_value": 0},
                    "monthly_breakdown": [dict(row) for row in monthly_results],
                    "category_breakdown": [dict(row) for row in category_year_results]
                }
            
            return {"error": "Unsupported period"}

    async def get_predictive_analytics(self, base_year: int = 2025) -> Dict[str, Any]:
        """Generate predictive analytics for next year based on current year data"""
        await self.init_pool()
        
        async with self.pool.acquire() as conn:
            # Get current year data for analysis
            current_year_query = """
                SELECT 
                    EXTRACT(MONTH FROM contract_date) as month,
                    COUNT(*) as contract_count,
                    SUM(ats_amount + jsl_amount + subscription_amount) as total_value,
                    category
                FROM contracts 
                WHERE EXTRACT(YEAR FROM contract_date) = $1
                GROUP BY EXTRACT(MONTH FROM contract_date), category
                ORDER BY month, category
            """
            current_data = await conn.fetch(current_year_query, base_year)
            
            # Get overall current year summary
            summary_query = """
                SELECT 
                    COUNT(*) as total_contracts,
                    SUM(ats_amount + jsl_amount + subscription_amount) as total_value,
                    AVG(ats_amount + jsl_amount + subscription_amount) as avg_value
                FROM contracts 
                WHERE EXTRACT(YEAR FROM contract_date) = $1
            """
            current_summary = await conn.fetchrow(summary_query, base_year)
            
            # Calculate monthly averages and trends
            monthly_data = {}
            category_data = {}
            
            for row in current_data:
                month = int(row['month'])
                category = row['category']
                value = float(row['total_value']) if row['total_value'] else 0
                count = int(row['contract_count'])
                
                if month not in monthly_data:
                    monthly_data[month] = {'value': 0, 'count': 0}
                monthly_data[month]['value'] += value
                monthly_data[month]['count'] += count
                
                if category not in category_data:
                    category_data[category] = {'value': 0, 'count': 0}
                category_data[category]['value'] += value
                category_data[category]['count'] += count
            
            # Generate predictions for next year (simple trend-based)
            next_year = base_year + 1
            
            # Calculate growth factors based on current trends
            # Simple approach: use average monthly growth or assume 5-15% growth
            total_current_value = float(current_summary['total_value']) if current_summary['total_value'] else 0
            total_current_contracts = int(current_summary['total_contracts']) if current_summary['total_contracts'] else 0
            
            # Assume 10% growth for projection (can be made more sophisticated)
            growth_factor = 1.10
            
            predicted_total_value = total_current_value * growth_factor
            predicted_total_contracts = int(total_current_contracts * growth_factor)
            
            # Generate monthly predictions
            monthly_predictions = []
            month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            for month in range(1, 13):
                if month in monthly_data:
                    predicted_value = monthly_data[month]['value'] * growth_factor
                    predicted_count = int(monthly_data[month]['count'] * growth_factor)
                else:
                    # For months with no data, use average
                    avg_monthly_value = total_current_value / 12
                    avg_monthly_count = total_current_contracts // 12
                    predicted_value = avg_monthly_value * growth_factor
                    predicted_count = max(1, avg_monthly_count)
                
                monthly_predictions.append({
                    'month': month,
                    'month_name': month_names[month-1],
                    'predicted_value': predicted_value,
                    'predicted_count': predicted_count
                })
            
            # Generate category predictions
            category_predictions = []
            for category, data in category_data.items():
                category_predictions.append({
                    'category': category,
                    'predicted_value': data['value'] * growth_factor,
                    'predicted_count': int(data['count'] * growth_factor),
                    'current_value': data['value'],
                    'current_count': data['count'],
                    'growth_amount': data['value'] * (growth_factor - 1)
                })
            
            return {
                "base_year": base_year,
                "prediction_year": next_year,
                "methodology": "Trend-based projection with 10% growth factor",
                "current_summary": {
                    "total_contracts": total_current_contracts,
                    "total_value": total_current_value,
                    "avg_value": float(current_summary['avg_value']) if current_summary['avg_value'] else 0
                },
                "predicted_summary": {
                    "total_contracts": predicted_total_contracts,
                    "total_value": predicted_total_value,
                    "avg_value": predicted_total_value / max(predicted_total_contracts, 1),
                    "growth_factor": growth_factor,
                    "projected_growth": predicted_total_value - total_current_value
                },
                "monthly_predictions": monthly_predictions,
                "category_predictions": sorted(category_predictions, key=lambda x: x['predicted_value'], reverse=True)
            }
