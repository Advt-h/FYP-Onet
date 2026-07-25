from bs4 import BeautifulSoup
import requests


def scrape_jobs(role: str) -> list[dict]:
    """
    Scrapes LinkedIn job listings for a given role.
    
    Args:
        role: Job role name (e.g., "Backend Developer")
        
    Returns:
        List of job dictionaries with keys: title, company, location, link
    """
    try:
        # Convert role to URL-friendly format
        search_term = role.lower().replace(" ", "+")
        
        # Make request to LinkedIn
        url = f"https://www.linkedin.com/jobs/search?keywords={search_term}&location=India"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        # Parse HTML
        soup = BeautifulSoup(response.content, "html.parser")
        
        # Find job cards
        job_cards = soup.find_all("div", class_="base-card")
        
        jobs = []
        for card in job_cards[:5]:  # Max 5 jobs
            # Extract title
            title_elem = card.find(class_="base-search-card__title")
            if not title_elem:
                continue
            title = title_elem.get_text(strip=True)
            
            # Extract company
            company_elem = card.find(class_="base-search-card__subtitle")
            company = company_elem.get_text(strip=True) if company_elem else ""
            
            # Extract location
            location_elem = card.find(class_="job-search-card__location")
            location = location_elem.get_text(strip=True) if location_elem else ""
            
            # Extract link
            link_elem = card.find("a", class_="base-card__full-link")
            link = link_elem.get("href", "") if link_elem else ""
            
            jobs.append({
                "title": title,
                "company": company,
                "location": location,
                "link": link
            })
        
        return jobs
        
    except Exception:
        return []
