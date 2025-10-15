"""
Unstructured Job Ads Dataset
============================

This creates realistic, unstructured job advertisements that mimic real job postings.
We'll then use LangChain to extract structured data from these unstructured texts.
"""

import pandas as pd
import json

# Unstructured job ads that look like real job postings
UNSTRUCTURED_JOB_ADS = [
    {
        "id": "job_001",
        "raw_text": """
Senior Software Engineer - TechCorp Spain
Madrid, Spain | Hybrid (3 days office, 2 days remote)

We are looking for a Senior Software Engineer to join our growing team in Madrid. 
You will be responsible for developing scalable web applications using Python and React. 
Experience with cloud platforms like AWS and containerization with Docker is required.

Requirements:
- 5+ years of experience in software development
- Strong knowledge of Python and JavaScript frameworks
- Experience with cloud platforms and microservices architecture
- Knowledge of SQL databases
- Experience with Git and CI/CD pipelines

What we offer:
- Competitive salary: 45,000 - 65,000 €
- Hybrid work model
- Professional development opportunities
- Great team environment

Apply now and join our innovative team!
        """.strip()
    },
    
    {
        "id": "job_002",
        "raw_text": """
Data Scientist - DataFlow Analytics
Barcelona, Spain | Fully Remote

Join our remote data science team! We're seeking a Data Scientist to analyze large datasets 
and build predictive models. You'll work with Python, pandas, and scikit-learn to extract 
insights from complex data.

What you'll do:
- Analyze large datasets using Python and pandas
- Build machine learning models with scikit-learn
- Write SQL queries to extract data
- Create data visualizations and reports
- Collaborate with cross-functional teams

Requirements:
- 3+ years in data science or related field
- Strong Python programming skills
- Experience with machine learning algorithms
- Knowledge of statistical analysis
- Experience with SQL databases

Benefits:
- Fully remote position with flexible hours
- Salary: 40,000 - 55,000 €
- Learning and development budget
- Health insurance

Ready to make an impact? Apply today!
        """.strip()
    },
    
    {
        "id": "job_003",
        "raw_text": """
Junior Frontend Developer - WebSolutions
Valencia, Spain | On-site

Exciting opportunity for a Junior Frontend Developer in Valencia! You'll work on modern 
web applications using React and TypeScript. Perfect role for someone starting their 
career in web development.

Your responsibilities:
- Develop user interfaces using React and TypeScript
- Write clean, maintainable CSS code
- Collaborate with designers and backend developers
- Use Git for version control
- Participate in code reviews

What we're looking for:
- 1+ years of frontend development experience
- Knowledge of React and JavaScript
- Understanding of modern web technologies
- Basic knowledge of TypeScript
- Good communication skills

We offer:
- Salary: 25,000 - 35,000 €
- On-site position with great team environment
- Mentorship and training programs
- Career growth opportunities

Join our team and grow with us!
        """.strip()
    },
    
    {
        "id": "job_004",
        "raw_text": """
Senior DevOps Engineer - CloudTech
Bilbao, Spain | Hybrid (2 days remote per week)

Senior DevOps Engineer needed in Bilbao to manage our cloud infrastructure. You'll work 
with AWS, Docker, and Kubernetes to ensure our applications run smoothly and efficiently.

Key responsibilities:
- Manage and optimize AWS cloud infrastructure
- Implement and maintain Docker containers
- Orchestrate applications with Kubernetes
- Automate deployment processes
- Monitor system performance and security
- Write Python scripts for automation

Requirements:
- 5+ years of experience in DevOps or related field
- Strong AWS knowledge and experience
- Experience with containerization (Docker)
- Knowledge of Kubernetes orchestration
- Python scripting skills
- Linux system administration experience

Compensation:
- Salary: 50,000 - 70,000 €
- Hybrid work model (2 days remote)
- Professional certifications support
- Health and dental insurance

Take your DevOps career to the next level!
        """.strip()
    },
    
    {
        "id": "job_005",
        "raw_text": """
Product Manager - InnovateLab
Sevilla, Spain | On-site

Product Manager role in Sevilla focusing on digital product development. You'll lead 
cross-functional teams using Agile methodologies and drive product strategy based on 
user research and data analysis.

What you'll do:
- Lead product strategy and roadmap development
- Conduct user research and data analysis
- Work with Agile and Scrum methodologies
- Collaborate with engineering, design, and marketing teams
- Define product requirements and user stories
- Analyze market trends and competitor products

Requirements:
- 3+ years in product management
- Experience with Agile/Scrum methodologies
- Strong analytical and communication skills
- Data-driven decision making approach
- User research experience
- Technical background preferred

Benefits:
- Salary: 35,000 - 50,000 €
- On-site position in Sevilla
- Professional development opportunities
- Flexible working hours

Shape the future of our products!
        """.strip()
    },
    
    {
        "id": "job_006",
        "raw_text": """
Machine Learning Engineer - AITech Solutions
Málaga, Spain | Fully Remote

Remote Senior ML Engineer position in Málaga. You'll develop and deploy machine learning 
models using TensorFlow and PyTorch. Work on cutting-edge AI projects with a fully 
remote team of experts.

Your role:
- Develop and deploy machine learning models
- Work with TensorFlow and PyTorch frameworks
- Optimize model performance and scalability
- Deploy models to AWS cloud infrastructure
- Collaborate with data scientists and engineers
- Implement MLOps best practices

Requirements:
- 5+ years in ML engineering or related field
- Expertise in deep learning frameworks (TensorFlow, PyTorch)
- Experience with model deployment and MLOps
- Strong Python programming skills
- AWS cloud experience
- Experience with large-scale data processing

Compensation:
- Salary: 55,000 - 75,000 €
- Fully remote position
- Cutting-edge technology stack
- Professional development budget

Join the AI revolution!
        """.strip()
    },
    
    {
        "id": "job_007",
        "raw_text": """
Full Stack Developer (Contract) - DigitalCraft
Zaragoza, Spain | Hybrid

Contract Full Stack Developer in Zaragoza. Build end-to-end web applications using 
Node.js, React, and MongoDB. 6-month contract with possibility of extension.

What you'll build:
- Full-stack web applications
- RESTful APIs using Node.js
- React frontend components
- MongoDB database design
- AWS cloud deployment
- CI/CD pipelines

Requirements:
- 3+ years full stack development experience
- Proficiency in JavaScript ecosystem
- Experience with Node.js and React
- Knowledge of NoSQL databases (MongoDB)
- AWS cloud experience
- Git and version control experience

Contract details:
- Duration: 6 months (extendable)
- Salary: 35,000 - 50,000 € (pro-rated)
- Hybrid work arrangement
- Immediate start available

Ready for your next challenge?
        """.strip()
    },
    
    {
        "id": "job_008",
        "raw_text": """
UX/UI Designer (Part-time) - DesignStudio
Alicante, Spain | Remote

Part-time remote UX/UI Designer for our design studio in Alicante. Create beautiful 
user interfaces and conduct user research. Perfect for someone building their design 
portfolio or looking for flexible work.

Your responsibilities:
- Create user interface designs using Figma
- Conduct user research and usability testing
- Design user flows and wireframes
- Create design systems and style guides
- Collaborate with development teams
- Use Adobe Creative Suite for design work

Requirements:
- 1+ years in UX/UI design
- Proficiency in Figma and Adobe Creative Suite
- Understanding of user-centered design principles
- Experience with prototyping tools
- Portfolio of design work
- Good communication skills

Part-time details:
- 20 hours per week
- Salary: 20,000 - 30,000 € (pro-rated)
- Fully remote position
- Flexible schedule

Express your creativity with us!
        """.strip()
    },
    
    {
        "id": "job_009",
        "raw_text": """
Junior Data Analyst - AnalyticsPro
Granada, Spain | On-site

Junior Data Analyst position in Granada. Analyze business data using SQL and Python. 
Create reports and dashboards to support decision-making. Great learning opportunity 
in a supportive environment.

What you'll analyze:
- Business performance data
- Customer behavior patterns
- Sales and marketing metrics
- Financial data analysis
- Create Excel reports and dashboards
- Write SQL queries for data extraction

Requirements:
- 1+ years in data analysis or related field
- Strong SQL skills and experience
- Basic Python knowledge (pandas, numpy)
- Attention to detail and accuracy
- Excel proficiency
- Analytical thinking

Benefits:
- Salary: 25,000 - 35,000 €
- On-site position in Granada
- Mentorship and training
- Career growth opportunities

Start your data career with us!
        """.strip()
    },
    
    {
        "id": "job_010",
        "raw_text": """
Senior Backend Developer - API Solutions
Córdoba, Spain | Fully Remote

Senior Backend Developer for API Solutions in Córdoba. Build robust REST APIs using 
Java and Spring Boot. Work with PostgreSQL and Docker in a fully remote environment.

Your technical focus:
- Develop RESTful APIs using Java and Spring Boot
- Design and optimize PostgreSQL databases
- Implement microservices architecture
- Use Docker for containerization
- Write unit and integration tests
- Monitor API performance and security

Requirements:
- 5+ years backend development experience
- Strong Java programming skills
- Experience with Spring framework
- PostgreSQL database design experience
- Docker containerization knowledge
- API design and documentation experience

Compensation:
- Salary: 45,000 - 65,000 €
- Fully remote position
- Flexible working hours
- Professional development support

Build the backbone of our applications!
        """.strip()
    }
]

def create_unstructured_job_ads_dataframe():
    """Create a DataFrame with unstructured job ads"""
    df = pd.DataFrame(UNSTRUCTURED_JOB_ADS)
    return df

def save_unstructured_job_ads():
    """Save unstructured job ads to CSV"""
    df = create_unstructured_job_ads_dataframe()
    df.to_csv('unstructured_job_ads.csv', index=False)
    print(f"Saved {len(df)} unstructured job ads to 'unstructured_job_ads.csv'")
    return df

if __name__ == "__main__":
    df = save_unstructured_job_ads()
    print("\nSample unstructured job ad:")
    print(df.iloc[0]['raw_text'][:200] + "...") 