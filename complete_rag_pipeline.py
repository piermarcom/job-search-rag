#!/usr/bin/env python3
"""
Complete RAG Pipeline for Job Search
====================================

This script implements a complete RAG pipeline with 4 components:
1. RAG to transform unstructured job ads into structured format
2. RAG to transform natural language queries into structured filters
3. RAG to search and rank job offers based on user queries
4. Evaluation of the pipeline using expected filters

Uses only LangChain components from the course notebooks.
"""

import os
import pandas as pd
import json
import argparse
from dotenv import load_dotenv, find_dotenv
from typing import List, Dict, Any

# Load environment variables
_ = load_dotenv(find_dotenv())

# LangChain imports will be performed lazily inside functions to support mock mode
from pydantic import BaseModel, Field

# Account for deprecation of LLM model (from course notebooks)
import datetime
current_date = datetime.datetime.now().date()
target_date = datetime.date(2024, 6, 12)

if current_date > target_date:
    llm_model = "gpt-3.5-turbo"
else:
    llm_model = "gpt-3.5-turbo-0301"

print("✅ Imports loaded successfully!")
print(f"🎯 Using model: {llm_model}")

# ----------------------------------------------------------------------------
# MOCK MODE UTILITIES (allow end-to-end execution without OpenAI API access)
# ----------------------------------------------------------------------------

def safe_json_loads(maybe_json: str) -> Dict[str, Any]:
    """Best-effort JSON parser for strings that may use single quotes."""
    try:
        return json.loads(maybe_json)
    except Exception:
        try:
            return json.loads(maybe_json.replace("'", '"'))
        except Exception:
            return {}


class MockChain:
    """Minimal mock replacement for LangChain's LLMChain.run(...) interface."""
    def __init__(self, fn):
        self._fn = fn

    def run(self, inputs: Dict[str, Any]) -> str:
        return self._fn(inputs)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

def load_datasets():
    """Load all datasets and return them"""
    print("\n📊 Loading datasets...")
    
    # Load taxonomy as knowledge base
    taxonomy_df = pd.read_csv('taxonomy.csv')
    print(f"📋 Taxonomy: {len(taxonomy_df)} items across {taxonomy_df['category'].nunique()} categories")
    
    # Load unstructured job ads
    unstructured_jobs_df = pd.read_csv('unstructured_job_ads.csv')
    print(f"📄 Unstructured job ads: {len(unstructured_jobs_df)} ads")
    
    # Load structured job ads for validation
    structured_jobs_df = pd.read_csv('job_ads.csv')
    print(f"🏗️ Structured job ads: {len(structured_jobs_df)} ads")
    
    # Load search queries
    search_queries_df = pd.read_csv('search_queries.csv')
    print(f"🔍 Search queries: {len(search_queries_df)} queries")
    
    # Load expected filters for evaluation
    expected_filters_df = pd.read_csv('expected_filters.csv')
    print(f"✅ Expected filters: {len(expected_filters_df)} filter mappings")
    
    print("\n📋 Taxonomy categories:")
    for category in taxonomy_df['category'].unique():
        count = len(taxonomy_df[taxonomy_df['category'] == category])
        print(f"  {category}: {count} items")
    
    return taxonomy_df, unstructured_jobs_df, structured_jobs_df, search_queries_df, expected_filters_df

# ============================================================================
# STEP 2: DEFINE PYDANTIC MODELS
# ============================================================================

class StructuredJobAd(BaseModel):
    """Structured job advertisement"""
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    location: str = Field(description="Job location")
    contract_type: str = Field(description="Contract type (Full-time, Part-time, Contract, etc.)")
    seniority: str = Field(description="Seniority level (Junior, Mid-level, Senior, etc.)")
    work_modality: str = Field(description="Work modality (Remote, On-site, Hybrid)")
    salary_range: str = Field(description="Salary range")
    skills: List[str] = Field(description="List of required skills")
    description: str = Field(description="Job description")
    requirements: str = Field(description="Job requirements")

class QueryFilters(BaseModel):
    """Structured query filters"""
    title: str = Field(description="Job title filter", default="")
    location: str = Field(description="Location filter", default="")
    contract_type: str = Field(description="Contract type filter", default="")
    seniority: str = Field(description="Seniority level filter", default="")
    work_modality: str = Field(description="Work modality filter", default="")
    skills: List[str] = Field(description="Required skills", default=[])

print("✅ Pydantic models defined!")

# ============================================================================
# STEP 3: COMPONENT 1 - RAG TO STRUCTURE JOB ADS
# ============================================================================

def create_job_structuring_rag(taxonomy_df, mock_mode: bool = False):
    """Create RAG system to structure job ads"""
    print("\n🔧 Component 1: RAG to Structure Job Ads")
    print("=" * 50)
    
    # Create taxonomy knowledge base
    taxonomy_text = "Job Search Taxonomy:\n\n"
    for category in taxonomy_df['category'].unique():
        category_items = taxonomy_df[taxonomy_df['category'] == category]['value'].tolist()
        taxonomy_text += f"{category}:\n"
        for item in category_items:
            taxonomy_text += f"  - {item}\n"
        taxonomy_text += "\n"
    
    if mock_mode:
        # Very simple heuristic extractor for demo purposes
        def mock_structuring(inputs: Dict[str, Any]) -> str:
            ad = inputs.get("job_ad", "")
            title = ""
            company = ""
            location = ""
            # crude heuristics from first line patterns
            first_line = ad.splitlines()[0] if ad else ""
            if " - " in first_line:
                parts = first_line.split(" - ", 1)
                title = parts[0].strip()
                company = parts[1].strip()
            for loc in taxonomy_df[taxonomy_df['category'] == 'locations']['value']:
                if loc in ad:
                    location = loc
                    break
            skills = []
            for skill in taxonomy_df[taxonomy_df['category'] == 'skills']['value']:
                if skill in ad:
                    skills.append(skill)
            data = {
                "title": title,
                "company": company,
                "location": location,
                "contract_type": "",
                "seniority": "",
                "work_modality": "",
                "salary_range": "",
                "skills": skills[:6],
                "description": ad[:240],
                "requirements": ""
            }
            return json.dumps(data, ensure_ascii=False)

        return MockChain(mock_structuring), taxonomy_text
    else:
        from langchain.prompts import ChatPromptTemplate
        from langchain.chat_models import ChatOpenAI
        from langchain.chains import LLMChain

        # Create prompt template for job structuring (from course notebooks pattern)
        job_structuring_prompt = ChatPromptTemplate.from_template(
            """You are an expert job data analyst. Your task is to extract structured information from unstructured job advertisements.

Use the following taxonomy to categorize job information:

{taxonomy}

Extract the following information from the job ad:
- title: Job title (must match one from the taxonomy)
- company: Company name
- location: Job location (must match one from the taxonomy)
- contract_type: Contract type (Full-time, Part-time, Contract, Internship, Freelance, Temporary)
- seniority: Seniority level (Junior, Mid-level, Senior, Lead, Principal, Manager, Director)
- work_modality: Work modality (Remote, On-site, Hybrid)
- salary_range: Salary range if mentioned
- skills: List of technical skills mentioned (must match skills from taxonomy)
- description: Brief job description
- requirements: Job requirements

Job Advertisement:
{job_ad}

Return the information in JSON format with these exact keys:
title, company, location, contract_type, seniority, work_modality, salary_range, skills, description, requirements
"""
        )

        # Initialize LLM (from course notebooks)
        llm = ChatOpenAI(temperature=0.0, model=llm_model)
        # Create chain for job structuring (from course notebooks)
        job_structuring_chain = LLMChain(
            llm=llm,
            prompt=job_structuring_prompt
        )
        return job_structuring_chain, taxonomy_text

def test_job_structuring(job_structuring_chain, taxonomy_text, unstructured_jobs_df):
    """Test the job structuring component"""
    print("🧪 Testing job structuring with first job ad...")
    test_job = unstructured_jobs_df.iloc[0]['raw_text']
    result = job_structuring_chain.run({
        "taxonomy": taxonomy_text,
        "job_ad": test_job
    })
    
    print("📄 Original unstructured job ad:")
    print("-" * 40)
    print(test_job[:200] + "...")
    print("\n🏗️ Structured output:")
    print("-" * 40)
    print(result)
    
    return result

# ============================================================================
# STEP 4: COMPONENT 2 - RAG TO STRUCTURE QUERIES
# ============================================================================

def create_query_structuring_rag(taxonomy_df, mock_mode: bool = False):
    """Create RAG system to structure queries"""
    print("\n🔧 Component 2: RAG to Structure Queries")
    print("=" * 50)
    
    # Create taxonomy knowledge base (reuse from component 1)
    taxonomy_text = "Job Search Taxonomy:\n\n"
    for category in taxonomy_df['category'].unique():
        category_items = taxonomy_df[taxonomy_df['category'] == category]['value'].tolist()
        taxonomy_text += f"{category}:\n"
        for item in category_items:
            taxonomy_text += f"  - {item}\n"
        taxonomy_text += "\n"
    
    if mock_mode:
        titles = taxonomy_df[taxonomy_df['category'] == 'job_titles']['value'].tolist()
        locations = taxonomy_df[taxonomy_df['category'] == 'locations']['value'].tolist()
        contract_types = taxonomy_df[taxonomy_df['category'] == 'contract_types']['value'].tolist()
        seniorities = taxonomy_df[taxonomy_df['category'] == 'seniority_levels']['value'].tolist()
        modalities = taxonomy_df[taxonomy_df['category'] == 'work_modalities']['value'].tolist()
        skills_all = taxonomy_df[taxonomy_df['category'] == 'skills']['value'].tolist()

        def mock_query_structuring(inputs: Dict[str, Any]) -> str:
            q = (inputs.get("query", "") or "").lower()
            def match_first(candidates):
                for c in candidates:
                    if c.lower() in q:
                        return c
                return ""
            result = {
                "title": match_first(titles),
                "location": match_first(locations),
                "contract_type": match_first(contract_types),
                "seniority": match_first(seniorities),
                "work_modality": match_first(modalities),
                "skills": [s for s in skills_all if s.lower() in q][:4]
            }
            return json.dumps(result, ensure_ascii=False)

        return MockChain(mock_query_structuring), taxonomy_text
    else:
        from langchain.prompts import ChatPromptTemplate
        from langchain.chat_models import ChatOpenAI
        from langchain.chains import LLMChain

        # Create prompt template for query structuring
        query_structuring_prompt = ChatPromptTemplate.from_template(
            """You are an expert job search query analyzer. Your task is to extract structured filters from natural language job search queries.

Use the following taxonomy to categorize query information:

{taxonomy}

Extract the following information from the search query:
- title: Job title (must match one from the taxonomy)
- location: Job location (must match one from the taxonomy)
- contract_type: Contract type (Full-time, Part-time, Contract, Internship, Freelance, Temporary)
- seniority: Seniority level (Junior, Mid-level, Senior, Lead, Principal, Manager, Director)
- work_modality: Work modality (Remote, On-site, Hybrid)
- skills: List of required skills (must match skills from taxonomy)

Search Query: {query}

Return the information in JSON format with these exact keys:
title, location, contract_type, seniority, work_modality, skills

If a field is not mentioned in the query, use empty string for text fields or empty list for skills.
"""
        )

        # Initialize LLM
        llm = ChatOpenAI(temperature=0.0, model=llm_model)
        # Create chain for query structuring
        query_structuring_chain = LLMChain(
            llm=llm,
            prompt=query_structuring_prompt
        )
        return query_structuring_chain, taxonomy_text

def test_query_structuring(query_structuring_chain, taxonomy_text, search_queries_df):
    """Test the query structuring component"""
    print("🧪 Testing query structuring with first query...")
    test_query = search_queries_df.iloc[0]['query']
    result = query_structuring_chain.run({
        "taxonomy": taxonomy_text,
        "query": test_query
    })
    
    print("🔍 Original query:")
    print("-" * 40)
    print(test_query)
    print("\n🏗️ Structured filters:")
    print("-" * 40)
    print(result)
    
    return result

# ============================================================================
# STEP 5: COMPONENT 3 - RAG FOR JOB SEARCH
# ============================================================================

def create_job_search_rag(structured_jobs_df, mock_mode: bool = False):
    """Create RAG system for job search"""
    print("\n🔧 Component 3: RAG for Job Search")
    print("=" * 50)
    
    # Create structured job ads knowledge base
    structured_jobs_text = "Structured Job Ads Database:\n\n"
    for idx, job in structured_jobs_df.iterrows():
        structured_jobs_text += f"Job {job['id']}:\n"
        structured_jobs_text += f"  Title: {job['title']}\n"
        structured_jobs_text += f"  Company: {job['company']}\n"
        structured_jobs_text += f"  Location: {job['location']}\n"
        structured_jobs_text += f"  Contract: {job['contract_type']}\n"
        structured_jobs_text += f"  Seniority: {job['seniority']}\n"
        structured_jobs_text += f"  Work Modality: {job['work_modality']}\n"
        structured_jobs_text += f"  Salary: {job['salary_range']}\n"
        structured_jobs_text += f"  Skills: {job['skills']}\n"
        structured_jobs_text += f"  Description: {job['description']}\n"
        structured_jobs_text += f"  Requirements: {job['requirements']}\n\n"
    
    if mock_mode:
        jobs_df = structured_jobs_df.copy()

        def score_job(filters: Dict[str, Any], job: Dict[str, Any]) -> int:
            score = 0
            if filters.get("title") and filters.get("title") == job.get("title"):
                score += 3
            if filters.get("location") and filters.get("location") == job.get("location"):
                score += 2
            if filters.get("contract_type") and filters.get("contract_type") == job.get("contract_type"):
                score += 1
            if filters.get("seniority") and filters.get("seniority") == job.get("seniority"):
                score += 2
            if filters.get("work_modality") and filters.get("work_modality") == job.get("work_modality"):
                score += 1
            if filters.get("skills"):
                overlap = len(set([s.lower() for s in filters["skills"]]) & set([s.lower() for s in job.get("skills", [])]))
                score += min(3, overlap)
            return score

        def mock_job_search(inputs: Dict[str, Any]) -> str:
            filters_raw = inputs.get("query_filters", "{}")
            filters = safe_json_loads(filters_raw)
            scored = []
            for _, row in jobs_df.iterrows():
                job = row.to_dict()
                sc = score_job(filters, job)
                scored.append((job["id"], sc, job))
            scored.sort(key=lambda x: x[1], reverse=True)
            lines = []
            for job_id, sc, job in scored[:5]:
                reason = []
                if filters.get("title") == job.get("title"):
                    reason.append("title match")
                if filters.get("location") == job.get("location"):
                    reason.append("location match")
                if filters.get("seniority") == job.get("seniority"):
                    reason.append("seniority match")
                if filters.get("work_modality") == job.get("work_modality"):
                    reason.append("modality match")
                lines.append(f"Job ID: {job_id} | Score: {min(10, sc + 5)}/10 | Reason: {', '.join(reason) or 'partial overlap'}")
            return "\n".join(lines)

        return MockChain(mock_job_search), structured_jobs_text
    else:
        from langchain.prompts import ChatPromptTemplate
        from langchain.chat_models import ChatOpenAI
        from langchain.chains import LLMChain

        # Create prompt template for job search
        job_search_prompt = ChatPromptTemplate.from_template(
            """You are an expert job search assistant. Your task is to find the best matching jobs based on user query filters.

Available Jobs:
{structured_jobs}

User Query Filters:
{query_filters}

Based on the user's query filters, rank the jobs from best match to least match.
For each job, provide:
1. Job ID
2. Match score (1-10, where 10 is perfect match)
3. Brief explanation of why it matches

Return the results in this format:
Job ID: [id] | Score: [score]/10 | Reason: [explanation]

Focus on matching:
- Job title similarity
- Location preference
- Contract type preference
- Seniority level
- Work modality preference
- Required skills overlap
"""
        )

        # Initialize LLM
        llm = ChatOpenAI(temperature=0.0, model=llm_model)
        # Create chain for job search
        job_search_chain = LLMChain(
            llm=llm,
            prompt=job_search_prompt
        )
        return job_search_chain, structured_jobs_text

def test_job_search(job_search_chain, structured_jobs_text, search_queries_df):
    """Test the job search component"""
    print("🧪 Testing job search with first query...")
    test_query_filters = search_queries_df.iloc[0]['expected_filters']
    result = job_search_chain.run({
        "structured_jobs": structured_jobs_text,
        "query_filters": test_query_filters
    })
    
    print("🔍 Query filters:")
    print("-" * 40)
    print(test_query_filters)
    print("\n🎯 Job search results:")
    print("-" * 40)
    print(result)
    
    return result

# ============================================================================
# STEP 6: COMPONENT 4 - EVALUATION
# ============================================================================

def create_evaluation_system(mock_mode: bool = False):
    """Create evaluation system"""
    print("\n🔧 Component 4: Evaluation")
    print("=" * 50)
    
    if mock_mode:
        def mock_eval(inputs: Dict[str, Any]) -> str:
            expected = safe_json_loads(str(inputs.get("expected_filters", {})))
            system = safe_json_loads(str(inputs.get("system_output", {})))
            matches = []
            mismatches = []
            score = 5
            for k, v in expected.items():
                if k == "skills":
                    exp = set([s.lower() for s in v])
                    got = set([s.lower() for s in system.get("skills", [])])
                    inter = exp & got
                    if inter:
                        matches.append(f"skills: {', '.join(sorted(inter))}")
                    missing = exp - got
                    if missing:
                        mismatches.append(f"skills missing: {', '.join(sorted(missing))}")
                else:
                    if system.get(k, "") == v:
                        matches.append(f"{k}: {v}")
                    else:
                        mismatches.append(f"{k}: expected {v}, got {system.get(k, '')}")
            score = 10 if not mismatches else max(3, 10 - len(mismatches) * 2)
            return json.dumps({
                "score": score,
                "explanation": "Heuristic comparison between expected and system output",
                "matches": matches,
                "mismatches": mismatches
            }, ensure_ascii=False)

        return MockChain(mock_eval)
    else:
        from langchain.prompts import ChatPromptTemplate
        from langchain.chat_models import ChatOpenAI
        from langchain.chains import LLMChain

        # Create evaluation prompt
        evaluation_prompt = ChatPromptTemplate.from_template(
            """You are an expert evaluator for job search systems. Your task is to evaluate how well the system's output matches the expected filters.

Expected Filters:
{expected_filters}

System Output:
{system_output}

Evaluate the system's performance on a scale of 1-10:
- 10: Perfect match - all expected filters correctly identified
- 8-9: Very good match - most filters correctly identified
- 6-7: Good match - some filters correctly identified
- 4-5: Fair match - few filters correctly identified
- 1-3: Poor match - most filters missed

Provide:
1. Score (1-10)
2. Brief explanation
3. Specific matches and mismatches

Return in JSON format:
{{"score": number, "explanation": "string", "matches": ["list"], "mismatches": ["list"]}}
"""
        )

        # Initialize LLM
        llm = ChatOpenAI(temperature=0.0, model=llm_model)
        # Create evaluation chain
        evaluation_chain = LLMChain(
            llm=llm,
            prompt=evaluation_prompt
        )
        return evaluation_chain

def test_evaluation(evaluation_chain, search_queries_df, query_structuring_chain, taxonomy_text):
    """Test the evaluation component"""
    print("🧪 Testing evaluation with first query...")
    expected = search_queries_df.iloc[0]['expected_filters']
    system_output = query_structuring_chain.run({
        "taxonomy": taxonomy_text,
        "query": search_queries_df.iloc[0]['query']
    })
    
    result = evaluation_chain.run({
        "expected_filters": expected,
        "system_output": system_output
    })
    
    print("✅ Expected filters:")
    print("-" * 40)
    print(expected)
    print("\n🤖 System output:")
    print("-" * 40)
    print(system_output)
    print("\n📊 Evaluation:")
    print("-" * 40)
    print(result)
    
    return result

# ============================================================================
# STEP 7: COMPLETE PIPELINE
# ============================================================================

def run_complete_pipeline(query_id, search_queries_df, query_structuring_chain, 
                         job_search_chain, evaluation_chain, taxonomy_text, structured_jobs_text):
    """Run the complete pipeline for a given query"""
    print(f"\n🔍 Processing Query {query_id}...")
    
    # Get query data
    query_data = search_queries_df[search_queries_df['id'] == query_id].iloc[0]
    query_text = query_data['query']
    expected_filters = query_data['expected_filters']
    
    print(f"📝 Query: {query_text}")
    print(f"✅ Expected: {expected_filters}")
    
    # Step 1: Structure the query
    print("\n🔧 Step 1: Structuring query...")
    structured_query = query_structuring_chain.run({
        "taxonomy": taxonomy_text,
        "query": query_text
    })
    print(f"🏗️ Structured: {structured_query}")
    
    # Step 2: Search for jobs
    print("\n🔧 Step 2: Searching jobs...")
    search_results = job_search_chain.run({
        "structured_jobs": structured_jobs_text,
        "query_filters": structured_query
    })
    print(f"🎯 Results: {search_results}")
    
    # Step 3: Evaluate
    print("\n🔧 Step 3: Evaluating...")
    evaluation = evaluation_chain.run({
        "expected_filters": expected_filters,
        "system_output": structured_query
    })
    print(f"📊 Evaluation: {evaluation}")
    
    return {
        "query": query_text,
        "expected": expected_filters,
        "structured": structured_query,
        "search_results": search_results,
        "evaluation": evaluation
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("🚀 Starting Complete RAG Pipeline for Job Search")
    print("=" * 60)
    parser = argparse.ArgumentParser(description="Run Complete RAG Pipeline")
    parser.add_argument("--mock", action="store_true", help="Run without OpenAI (deterministic mock mode)")
    args = parser.parse_args()

    openai_key = os.environ.get("OPENAI_API_KEY", "")
    mock_mode = bool(args.mock or not openai_key)
    if mock_mode:
        print("⚠️ Running in MOCK MODE (no OpenAI API calls). Set OPENAI_API_KEY to use real LLM.")
    else:
        print("🔐 OPENAI_API_KEY detected. Using real LLM calls.")
    
    # Step 1: Load data
    taxonomy_df, unstructured_jobs_df, structured_jobs_df, search_queries_df, expected_filters_df = load_datasets()
    
    # Step 2: Create Component 1 - Job Structuring RAG
    job_structuring_chain, taxonomy_text = create_job_structuring_rag(taxonomy_df, mock_mode=mock_mode)
    test_job_structuring(job_structuring_chain, taxonomy_text, unstructured_jobs_df)
    
    # Step 3: Create Component 2 - Query Structuring RAG
    query_structuring_chain, taxonomy_text = create_query_structuring_rag(taxonomy_df, mock_mode=mock_mode)
    test_query_structuring(query_structuring_chain, taxonomy_text, search_queries_df)
    
    # Step 4: Create Component 3 - Job Search RAG
    job_search_chain, structured_jobs_text = create_job_search_rag(structured_jobs_df, mock_mode=mock_mode)
    test_job_search(job_search_chain, structured_jobs_text, search_queries_df)
    
    # Step 5: Create Component 4 - Evaluation System
    evaluation_chain = create_evaluation_system(mock_mode=mock_mode)
    test_evaluation(evaluation_chain, search_queries_df, query_structuring_chain, taxonomy_text)
    
    # Step 6: Test Complete Pipeline
    print("\n🚀 Complete Pipeline Test")
    print("=" * 50)
    
    print("🧪 Testing complete pipeline with first 3 queries...")
    results = []
    for i in range(1, 4):
        query_id = f"query_{i:03d}"
        result = run_complete_pipeline(
            query_id, search_queries_df, query_structuring_chain, 
            job_search_chain, evaluation_chain, taxonomy_text, structured_jobs_text
        )
        results.append(result)
    
    print("\n✅ Complete pipeline test finished!")
    print(f"📊 Processed {len(results)} queries successfully")
    
    # Step 7: Summary
    print("\n📋 Summary and Next Steps")
    print("=" * 50)
    
    print("✅ Successfully implemented:")
    print("1. 🔧 RAG to structure unstructured job ads")
    print("2. 🔧 RAG to structure natural language queries")
    print("3. 🔧 RAG to search and rank job offers")
    print("4. 📊 Evaluation system using expected filters")
    
    print("\n🎯 Key Components:")
    print("- Taxonomy-based knowledge base")
    print("- Pydantic models for structured output")
    print("- LLMChain for each processing step")
    print("- Evaluation with scoring system")
    
    print("\n🚀 Next Steps:")
    print("- Test with more queries")
    print("- Improve prompt engineering")
    print("- Add more sophisticated ranking")
    print("- Implement batch processing")
    print("- Add error handling")
    
    print("\n🎉 RAG Pipeline Complete!")

if __name__ == "__main__":
    main() 