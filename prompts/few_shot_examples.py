"""
Few-Shot Examples for Improved Clause Extraction (Bonus Feature).

Hand-crafted examples that demonstrate the expected extraction behavior.
These examples are used in few-shot prompting mode to improve the LLM's
accuracy and consistency in extracting legal clauses.
"""

import json

CLAUSE_EXTRACTION_EXAMPLES = [
    {
        "input": """SECTION 8. TERMINATION
8.1 Termination for Convenience. Either party may terminate this Agreement upon sixty (60) days prior written notice to the other party.
8.2 Termination for Cause. Either party may terminate this Agreement immediately upon written notice if the other party: (a) materially breaches any provision of this Agreement and fails to cure such breach within thirty (30) days after receipt of written notice; or (b) becomes insolvent, files for bankruptcy, or makes an assignment for the benefit of creditors.
8.3 Effect of Termination. Upon termination, all licenses granted hereunder shall immediately cease, and each party shall return or destroy all Confidential Information of the other party.

SECTION 9. CONFIDENTIALITY
9.1 Definition. "Confidential Information" means all non-public information disclosed by either party to the other party, whether orally, in writing, or by inspection, including but not limited to trade secrets, business plans, financial information, customer data, and technical specifications.
9.2 Obligations. The receiving party agrees to: (a) hold all Confidential Information in strict confidence; (b) not disclose Confidential Information to any third party without prior written consent; (c) use Confidential Information solely for the purposes of this Agreement; and (d) protect Confidential Information using the same degree of care it uses for its own confidential information, but no less than reasonable care.
9.3 Exceptions. Confidential Information does not include information that: (a) is or becomes publicly available without breach of this Agreement; (b) was known to the receiving party prior to disclosure; (c) is independently developed without use of Confidential Information; or (d) is required to be disclosed by law or court order.

SECTION 10. LIMITATION OF LIABILITY
10.1 IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, OR PUNITIVE DAMAGES ARISING OUT OF THIS AGREEMENT.
10.2 THE TOTAL AGGREGATE LIABILITY OF EITHER PARTY SHALL NOT EXCEED THE TOTAL FEES PAID OR PAYABLE UNDER THIS AGREEMENT DURING THE TWELVE (12) MONTH PERIOD PRECEDING THE EVENT GIVING RISE TO THE CLAIM.""",
        "output": json.dumps(
            {
                "termination_clause": "Either party may terminate this Agreement upon sixty (60) days prior written notice to the other party. Either party may terminate this Agreement immediately upon written notice if the other party: (a) materially breaches any provision of this Agreement and fails to cure such breach within thirty (30) days after receipt of written notice; or (b) becomes insolvent, files for bankruptcy, or makes an assignment for the benefit of creditors. Upon termination, all licenses granted hereunder shall immediately cease, and each party shall return or destroy all Confidential Information of the other party.",
                "confidentiality_clause": "\"Confidential Information\" means all non-public information disclosed by either party to the other party, whether orally, in writing, or by inspection, including but not limited to trade secrets, business plans, financial information, customer data, and technical specifications. The receiving party agrees to: (a) hold all Confidential Information in strict confidence; (b) not disclose Confidential Information to any third party without prior written consent; (c) use Confidential Information solely for the purposes of this Agreement; and (d) protect Confidential Information using the same degree of care it uses for its own confidential information, but no less than reasonable care.",
                "liability_clause": "IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, OR PUNITIVE DAMAGES ARISING OUT OF THIS AGREEMENT. THE TOTAL AGGREGATE LIABILITY OF EITHER PARTY SHALL NOT EXCEED THE TOTAL FEES PAID OR PAYABLE UNDER THIS AGREEMENT DURING THE TWELVE (12) MONTH PERIOD PRECEDING THE EVENT GIVING RISE TO THE CLAIM.",
            },
            indent=2,
        ),
    },
    {
        "input": """ARTICLE V - TERM AND TERMINATION
5.1 This Agreement shall commence on the Effective Date and shall continue for a period of three (3) years unless earlier terminated as provided herein.
5.2 The Company may terminate this Agreement at any time without cause upon providing ninety (90) days written notice to the Contractor.
5.3 Either party may terminate this Agreement for cause if the other party fails to perform any material obligation and does not remedy such failure within fifteen (15) business days of receiving notice.

ARTICLE VII - INDEMNIFICATION
7.1 The Contractor shall indemnify and hold harmless the Company from and against any and all claims, damages, losses, costs, and expenses (including reasonable attorneys' fees) arising from the Contractor's negligence or willful misconduct.
7.2 EXCEPT FOR OBLIGATIONS UNDER ARTICLE VII, NEITHER PARTY SHALL BE LIABLE FOR LOST PROFITS OR ANY FORM OF INDIRECT DAMAGES.""",
        "output": json.dumps(
            {
                "termination_clause": "This Agreement shall commence on the Effective Date and shall continue for a period of three (3) years unless earlier terminated as provided herein. The Company may terminate this Agreement at any time without cause upon providing ninety (90) days written notice to the Contractor. Either party may terminate this Agreement for cause if the other party fails to perform any material obligation and does not remedy such failure within fifteen (15) business days of receiving notice.",
                "confidentiality_clause": "Not found",
                "liability_clause": "The Contractor shall indemnify and hold harmless the Company from and against any and all claims, damages, losses, costs, and expenses (including reasonable attorneys' fees) arising from the Contractor's negligence or willful misconduct. EXCEPT FOR OBLIGATIONS UNDER ARTICLE VII, NEITHER PARTY SHALL BE LIABLE FOR LOST PROFITS OR ANY FORM OF INDIRECT DAMAGES.",
            },
            indent=2,
        ),
    },
]
