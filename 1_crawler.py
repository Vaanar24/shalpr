# 1_crawler.py (Full Website Crawler & Scraper)
import time
import json
import os
import re
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import requests
from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from webdriver_manager.chrome import ChromeDriverManager

# --- Configuration ---
START_URL = "https://www.sbjit.edu.in/"
OUTPUT_DIR = "scraped_data"
# Limit the number of pages to avoid excessively long runs during testing
MAX_PAGES_TO_SCRAPE = 25 

def discover_links(start_url):
    """Crawls the website to discover all internal links."""
    print(f"Starting link discovery from: {start_url}")
    
    # Use a set to store links to avoid duplicates
    links_to_visit = {start_url}
    visited_links = set()
    
    headers = {'User-Agent': 'SBJITChatbotCrawler/1.0'}

    while links_to_visit and len(visited_links) < MAX_PAGES_TO_SCRAPE:
        url = links_to_visit.pop()
        if url in visited_links:
            continue
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            visited_links.add(url)
            print(f"  -> Crawling: {url} ({len(visited_links)}/{MAX_PAGES_TO_SCRAPE})")
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                # Create an absolute URL from a relative one (e.g., /about-us)
                full_url = urljoin(start_url, href)
                
                # --- Filtering Logic ---
                # 1. Ensure it's on the same domain
                # 2. Ensure it's not an anchor link (#) or a link to a file
                if urlparse(full_url).netloc == urlparse(start_url).netloc and \
                   '#' not in full_url and \
                   not any(ext in full_url for ext in ['.pdf', '.jpg', '.png', '.zip']):
                    if full_url not in visited_links:
                        links_to_visit.add(full_url)

        except requests.RequestException as e:
            print(f"    -> Could not fetch {url}: {e}")
            
    print(f"Discovery complete. Found {len(visited_links)} valid pages.")
    return list(visited_links)

def scrape_page_content(url):
    """Scrapes the meaningful text content from a single URL using Selenium."""
    print(f"  -> Scraping content from: {url}")
    
    options = webdriver.ChromeOptions()
    options.add_argument('--headless')
    options.add_argument('--log-level=3')
    options.add_argument("user-agent=SBJITChatbotScraper/1.0")
    options.add_experimental_option('excludeSwitches', ['enable-logging'])

    try:
        driver = webdriver.Chrome(service=ChromeService(ChromeDriverManager().install()), options=options)
        driver.get(url)
        time.sleep(5)
        html_content = driver.page_source
    finally:
        if 'driver' in locals():
            driver.quit()

    soup = BeautifulSoup(html_content, 'html.parser')
    
    body = soup.find('body')
    if not body:
        return None, None
        
    all_text = body.get_text(separator='\n', strip=True)
    meaningful_lines = [line for line in all_text.splitlines() if len(line.split()) > 3]
    clean_content = '\n'.join(meaningful_lines)
    
    page_title = soup.title.string.strip() if soup.title else url
    
    return page_title, clean_content

if __name__ == "__main__":
    # 1. Discover all the links on the website
    all_links = discover_links(START_URL)
    
    # 2. Scrape the content from each discovered link
    print("\nStarting content scraping for all discovered pages...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for i, link in enumerate(all_links):
        title, content = scrape_page_content(link)
        
        if content:
            # Create a safe filename from the URL path
            filename = urlparse(link).path.strip('/').replace('/', '_') or "homepage"
            filename += ".json"
            
            data = {
                "title": title,
                "source_url": link,
                "content": content
            }
            
            filepath = os.path.join(OUTPUT_DIR, filename)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            print(f"    -> ✅ Saved data to {filename}")
            
    print("\nFull website scan and scrape complete.")