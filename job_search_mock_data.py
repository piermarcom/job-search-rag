"""
Mock Dataset for Job Search RAG Pipeline
========================================

This script creates a comprehensive mock dataset for simulating a job search
application using LangChain for natural language query processing and RAG-style
job retrieval.

Components:
1. Taxonomy: Job titles, locations, contract types, seniority levels, work modalities
2. Job Ads: Mock job offers with structured data
3. Search Queries: Natural language queries users might type
4. Expected Filters: Ground truth for query interpretation
"""

import pandas as pd
import json
from typing import Dict, List, Any

# =============================================================================
# 1. TAXONOMY - Structured categories for job search filters
# =============================================================================

TAXONOMY = {
    "job_titles": [
        "Software Engineer",
        "Data Scientist", 
        "Product Manager",
        "DevOps Engineer",
        "Frontend Developer",
        "Backend Developer",
        "Full Stack Developer",
        "Machine Learning Engineer",
        "UX/UI Designer",
        "QA Engineer",
        "Data Analyst",
        "Business Analyst",
        "Project Manager",
        "Scrum Master",
        "Technical Lead"
    ],
    
    "locations": [
        "Madrid",
        "Barcelona", 
        "Valencia",
        "Sevilla",
        "Bilbao",
        "Málaga",
        "Zaragoza",
        "Alicante",
        "Granada",
        "Córdoba",
        "Remote",
        "Hybrid"
    ],
    
    "contract_types": [
        "Full-time",
        "Part-time", 
        "Contract",
        "Internship",
        "Freelance",
        "Temporary"
    ],
    
    "seniority_levels": [
        "Junior",
        "Mid-level",
        "Senior",
        "Lead",
        "Principal",
        "Manager",
        "Director"
    ],
    
    "work_modalities": [
        "Remote",
        "On-site",
        "Hybrid"
    ],
    
    "skills": [
        "Python",
        "JavaScript",
        "Java",
        "React",
        "Node.js",
        "SQL",
        "AWS",
        "Docker",
        "Kubernetes",
        "Machine Learning",
        "Data Analysis",
        "Agile",
        "Scrum",
        "Git",
        "REST APIs",
        "GraphQL",
        "TypeScript",
        "Vue.js",
        "Angular",
        "MongoDB",
        "PostgreSQL",
        "Redis",
        "Elasticsearch",
        "TensorFlow",
        "PyTorch",
        "Pandas",
        "NumPy",
        "Scikit-learn"
    ]
}

# =============================================================================
# 2. JOB ADS - Mock job offers with realistic descriptions
# =============================================================================

JOB_ADS = [
    {
        "id": "job_001",
        "title": "Senior Software Engineer",
        "company": "TechCorp Spain",
        "location": "Madrid",
        "contract_type": "Full-time",
        "seniority": "Senior",
        "work_modality": "Hybrid",
        "salary_range": "45,000 - 65,000 €",
        "skills": ["Python", "React", "AWS", "Docker", "SQL"],
        "description": "We are looking for a Senior Software Engineer to join our growing team in Madrid. You will be responsible for developing scalable web applications using Python and React. Experience with cloud platforms like AWS and containerization with Docker is required. You'll work in a hybrid environment with 3 days in office and 2 days remote.",
        "requirements": "5+ years of experience in software development, strong knowledge of Python and JavaScript frameworks, experience with cloud platforms and microservices architecture."
    },
    
    {
        "id": "job_002", 
        "title": "Data Scientist",
        "company": "DataFlow Analytics",
        "location": "Barcelona",
        "contract_type": "Full-time",
        "seniority": "Mid-level",
        "work_modality": "Remote",
        "salary_range": "40,000 - 55,000 €",
        "skills": ["Python", "Machine Learning", "SQL", "Pandas", "Scikit-learn"],
        "description": "Join our remote data science team! We're seeking a Data Scientist to analyze large datasets and build predictive models. You'll work with Python, pandas, and scikit-learn to extract insights from complex data. This is a fully remote position with flexible hours.",
        "requirements": "3+ years in data science, strong Python skills, experience with machine learning algorithms and statistical analysis."
    },
    
    {
        "id": "job_003",
        "title": "Frontend Developer",
        "company": "WebSolutions",
        "location": "Valencia", 
        "contract_type": "Full-time",
        "seniority": "Junior",
        "work_modality": "On-site",
        "salary_range": "25,000 - 35,000 €",
        "skills": ["JavaScript", "React", "TypeScript", "CSS", "Git"],
        "description": "Exciting opportunity for a Junior Frontend Developer in Valencia! You'll work on modern web applications using React and TypeScript. Perfect role for someone starting their career in web development. On-site position with great team environment.",
        "requirements": "1+ years of frontend development, knowledge of React, JavaScript, and modern web technologies."
    },
    
    {
        "id": "job_004",
        "title": "DevOps Engineer",
        "company": "CloudTech",
        "location": "Bilbao",
        "contract_type": "Full-time", 
        "seniority": "Senior",
        "work_modality": "Hybrid",
        "salary_range": "50,000 - 70,000 €",
        "skills": ["AWS", "Docker", "Kubernetes", "Python", "Linux"],
        "description": "Senior DevOps Engineer needed in Bilbao to manage our cloud infrastructure. You'll work with AWS, Docker, and Kubernetes to ensure our applications run smoothly. Hybrid work model with 2 days remote per week.",
        "requirements": "5+ years in DevOps, strong AWS knowledge, experience with containerization and orchestration tools."
    },
    
    {
        "id": "job_005",
        "title": "Product Manager",
        "company": "InnovateLab",
        "location": "Sevilla",
        "contract_type": "Full-time",
        "seniority": "Mid-level", 
        "work_modality": "On-site",
        "salary_range": "35,000 - 50,000 €",
        "skills": ["Agile", "Scrum", "Product Strategy", "Data Analysis", "User Research"],
        "description": "Product Manager role in Sevilla focusing on digital product development. You'll lead cross-functional teams using Agile methodologies and drive product strategy based on user research and data analysis.",
        "requirements": "3+ years in product management, experience with Agile/Scrum, strong analytical and communication skills."
    },
    
    {
        "id": "job_006",
        "title": "Machine Learning Engineer",
        "company": "AITech Solutions",
        "location": "Málaga",
        "contract_type": "Full-time",
        "seniority": "Senior",
        "work_modality": "Remote",
        "salary_range": "55,000 - 75,000 €",
        "skills": ["Python", "Machine Learning", "TensorFlow", "PyTorch", "AWS"],
        "description": "Remote Senior ML Engineer position in Málaga. You'll develop and deploy machine learning models using TensorFlow and PyTorch. Work on cutting-edge AI projects with a fully remote team.",
        "requirements": "5+ years in ML engineering, expertise in deep learning frameworks, experience with model deployment and MLOps."
    },
    
    {
        "id": "job_007",
        "title": "Full Stack Developer",
        "company": "DigitalCraft",
        "location": "Zaragoza",
        "contract_type": "Contract",
        "seniority": "Mid-level",
        "work_modality": "Hybrid", 
        "salary_range": "35,000 - 50,000 €",
        "skills": ["JavaScript", "Node.js", "React", "MongoDB", "AWS"],
        "description": "Contract Full Stack Developer in Zaragoza. Build end-to-end web applications using Node.js, React, and MongoDB. 6-month contract with possibility of extension. Hybrid work arrangement.",
        "requirements": "3+ years full stack development, proficiency in JavaScript ecosystem, experience with NoSQL databases."
    },
    
    {
        "id": "job_008",
        "title": "UX/UI Designer",
        "company": "DesignStudio",
        "location": "Alicante",
        "contract_type": "Part-time",
        "seniority": "Junior",
        "work_modality": "Remote",
        "salary_range": "20,000 - 30,000 €",
        "skills": ["Figma", "Adobe Creative Suite", "User Research", "Prototyping", "Design Systems"],
        "description": "Part-time remote UX/UI Designer for our design studio in Alicante. Create beautiful user interfaces and conduct user research. Perfect for someone building their design portfolio.",
        "requirements": "1+ years in UX/UI design, proficiency in design tools, understanding of user-centered design principles."
    },
    
    {
        "id": "job_009",
        "title": "Data Analyst",
        "company": "AnalyticsPro",
        "location": "Granada",
        "contract_type": "Full-time",
        "seniority": "Junior",
        "work_modality": "On-site",
        "salary_range": "25,000 - 35,000 €",
        "skills": ["SQL", "Python", "Pandas", "Data Analysis", "Excel"],
        "description": "Junior Data Analyst position in Granada. Analyze business data using SQL and Python. Create reports and dashboards to support decision-making. Great learning opportunity in a supportive environment.",
        "requirements": "1+ years in data analysis, strong SQL skills, basic Python knowledge, attention to detail."
    },
    
    {
        "id": "job_010",
        "title": "Backend Developer",
        "company": "API Solutions",
        "location": "Córdoba",
        "contract_type": "Full-time",
        "seniority": "Senior",
        "work_modality": "Remote",
        "salary_range": "45,000 - 65,000 €",
        "skills": ["Java", "Spring Boot", "PostgreSQL", "REST APIs", "Docker"],
        "description": "Senior Backend Developer for API Solutions in Córdoba. Build robust REST APIs using Java and Spring Boot. Work with PostgreSQL and Docker in a fully remote environment.",
        "requirements": "5+ years backend development, strong Java skills, experience with Spring framework and database design."
    }
]

# =============================================================================
# 3. SEARCH QUERIES - Natural language queries users might type
# =============================================================================

SEARCH_QUERIES = [
    {
        "id": "query_001",
        "query": "I'm looking for a remote junior dev job with Python",
        "expected_filters": {
            "work_modality": "Remote",
            "seniority": "Junior",
            "skills": ["Python"]
        }
    },
    
    {
        "id": "query_002", 
        "query": "Senior software engineer position in Madrid with React experience",
        "expected_filters": {
            "seniority": "Senior",
            "title": "Software Engineer",
            "location": "Madrid",
            "skills": ["React"]
        }
    },
    
    {
        "id": "query_003",
        "query": "Data scientist job in Barcelona, preferably remote",
        "expected_filters": {
            "title": "Data Scientist",
            "location": "Barcelona",
            "work_modality": "Remote"
        }
    },
    
    {
        "id": "query_004",
        "query": "Full-time frontend developer Valencia",
        "expected_filters": {
            "contract_type": "Full-time",
            "title": "Frontend Developer", 
            "location": "Valencia"
        }
    },
    
    {
        "id": "query_005",
        "query": "DevOps engineer with AWS and Docker experience",
        "expected_filters": {
            "title": "DevOps Engineer",
            "skills": ["AWS", "Docker"]
        }
    },
    
    {
        "id": "query_006",
        "query": "Product manager job, mid-level, hybrid work",
        "expected_filters": {
            "title": "Product Manager",
            "seniority": "Mid-level",
            "work_modality": "Hybrid"
        }
    },
    
    {
        "id": "query_007",
        "query": "Machine learning engineer remote position",
        "expected_filters": {
            "title": "Machine Learning Engineer",
            "work_modality": "Remote"
        }
    },
    
    {
        "id": "query_008",
        "query": "Part-time UX designer job",
        "expected_filters": {
            "contract_type": "Part-time",
            "title": "UX/UI Designer"
        }
    },
    
    {
        "id": "query_009",
        "query": "Senior backend developer with Java and Spring experience",
        "expected_filters": {
            "seniority": "Senior",
            "title": "Backend Developer",
            "skills": ["Java", "Spring Boot"]
        }
    },
    
    {
        "id": "query_010",
        "query": "Data analyst position in Granada, on-site",
        "expected_filters": {
            "title": "Data Analyst",
            "location": "Granada",
            "work_modality": "On-site"
        }
    }
]

# =============================================================================
# 4. HELPER FUNCTIONS TO CREATE PANDAS DATAFRAMES
# =============================================================================

def create_taxonomy_dataframe() -> pd.DataFrame:
    """Convert taxonomy dict to a flat DataFrame for easy querying."""
    taxonomy_data = []
    
    for category, items in TAXONOMY.items():
        for item in items:
            taxonomy_data.append({
                "category": category,
                "value": item
            })
    
    return pd.DataFrame(taxonomy_data)

def create_jobs_dataframe() -> pd.DataFrame:
    """Convert job ads to DataFrame."""
    return pd.DataFrame(JOB_ADS)

def create_queries_dataframe() -> pd.DataFrame:
    """Convert search queries to DataFrame."""
    return pd.DataFrame(SEARCH_QUERIES)

def create_expected_filters_dataframe() -> pd.DataFrame:
    """Create a separate DataFrame for expected filters."""
    filters_data = []
    
    for query in SEARCH_QUERIES:
        query_id = query["id"]
        filters = query["expected_filters"]
        
        for filter_type, filter_value in filters.items():
            if isinstance(filter_value, list):
                for value in filter_value:
                    filters_data.append({
                        "query_id": query_id,
                        "filter_type": filter_type,
                        "filter_value": value
                    })
            else:
                filters_data.append({
                    "query_id": query_id,
                    "filter_type": filter_type,
                    "filter_value": filter_value
                })
    
    return pd.DataFrame(filters_data)

# =============================================================================
# 5. MAIN FUNCTION TO GENERATE AND DISPLAY ALL DATA
# =============================================================================

def generate_mock_dataset():
    """Generate and display all mock data for the job search RAG pipeline."""
    
    print("🧠 JOB SEARCH RAG PIPELINE - MOCK DATASET")
    print("=" * 60)
    
    # Create DataFrames
    taxonomy_df = create_taxonomy_dataframe()
    jobs_df = create_jobs_dataframe()
    queries_df = create_queries_dataframe()
    filters_df = create_expected_filters_dataframe()
    
    # Display summary
    print(f"\n📊 DATASET SUMMARY:")
    print(f"• Taxonomy categories: {len(TAXONOMY)}")
    print(f"• Total taxonomy items: {len(taxonomy_df)}")
    print(f"• Job ads: {len(jobs_df)}")
    print(f"• Search queries: {len(queries_df)}")
    print(f"• Expected filter mappings: {len(filters_df)}")
    
    # Display taxonomy
    print(f"\n🏷️ TAXONOMY STRUCTURE:")
    for category, items in TAXONOMY.items():
        print(f"• {category.replace('_', ' ').title()}: {len(items)} items")
    
    # Display sample job ads
    print(f"\n💼 SAMPLE JOB ADS (first 3):")
    for i, job in enumerate(jobs_df.head(3).to_dict('records')):
        print(f"\n{i+1}. {job['title']} at {job['company']}")
        print(f"   Location: {job['location']} | Type: {job['contract_type']}")
        print(f"   Seniority: {job['seniority']} | Modality: {job['work_modality']}")
        print(f"   Skills: {', '.join(job['skills'][:3])}...")
    
    # Display sample queries
    print(f"\n🔍 SAMPLE SEARCH QUERIES (first 3):")
    for i, query in enumerate(queries_df.head(3).to_dict('records')):
        print(f"\n{i+1}. Query: '{query['query']}'")
        filters = query['expected_filters']
        filter_str = ", ".join([f"{k}: {v}" for k, v in filters.items()])
        print(f"   Expected filters: {filter_str}")
    
    return {
        "taxonomy": taxonomy_df,
        "jobs": jobs_df, 
        "queries": queries_df,
        "filters": filters_df,
        "raw_taxonomy": TAXONOMY,
        "raw_jobs": JOB_ADS,
        "raw_queries": SEARCH_QUERIES
    }

def save_dataset_to_files():
    """Save the dataset to JSON and CSV files for easy access."""
    
    # Create DataFrames
    taxonomy_df = create_taxonomy_dataframe()
    jobs_df = create_jobs_dataframe()
    queries_df = create_queries_dataframe()
    filters_df = create_expected_filters_dataframe()
    
    # Save to CSV files
    taxonomy_df.to_csv("taxonomy.csv", index=False)
    jobs_df.to_csv("job_ads.csv", index=False)
    queries_df.to_csv("search_queries.csv", index=False)
    filters_df.to_csv("expected_filters.csv", index=False)
    
    # Save raw data to JSON
    dataset = {
        "taxonomy": TAXONOMY,
        "job_ads": JOB_ADS,
        "search_queries": SEARCH_QUERIES
    }
    
    with open("job_search_dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 FILES SAVED:")
    print(f"• taxonomy.csv - {len(taxonomy_df)} taxonomy items")
    print(f"• job_ads.csv - {len(jobs_df)} job advertisements")
    print(f"• search_queries.csv - {len(queries_df)} search queries")
    print(f"• expected_filters.csv - {len(filters_df)} filter mappings")
    print(f"• job_search_dataset.json - Complete dataset in JSON format")

if __name__ == "__main__":
    # Generate and display the dataset
    dataset = generate_mock_dataset()
    
    # Save to files
    save_dataset_to_files()
    
    print(f"\n✅ Mock dataset generation complete!")
    print(f"📚 Ready for LangChain RAG pipeline development!") 