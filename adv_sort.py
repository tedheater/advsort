#!/usr/bin/env python3
"""
Interactive Image Sorter for LM Studio/Ollama with Rollback
Sort images by custom criteria using your vision model
Includes rollback feature to undo sorting and reasoning for classifications
Supports both LM Studio and Ollama with automatic detection
"""

import os
import sys
import json
import shutil
import base64
import requests
import time
import re
from pathlib import Path

class ImageSorter:
    def __init__(self, api_type="auto", api_url=None, model_name=None, image_max_size=512, system_prompt=None, verbose=False):
        self.api_type = api_type
        self.model_name = model_name
        self.image_max_size = image_max_size
        self.system_prompt = system_prompt or "You are a precise image classification assistant. Analyze images carefully and respond with only the requested format."
        self.verbose = verbose
        
        # Determine API type and URL
        if api_type == "auto":
            self.api_type, self.api_url = self._detect_api()
        else:
            self.api_type = api_type
            if api_url:
                self.api_url = api_url
            elif api_type == "lmstudio":
                self.api_url = "http://127.0.0.1:1234"
            elif api_type == "ollama":
                self.api_url = "http://127.0.0.1:11434"
        
        # Set API endpoint based on type
        if self.api_type == "lmstudio":
            self.api_endpoint = f"{self.api_url}/v1/chat/completions"
        elif self.api_type == "ollama":
            self.api_endpoint = f"{self.api_url}/api/chat"
    
    def _detect_api(self):
        """Auto-detect which API is available"""
        # Try LM Studio first
        try:
            response = requests.get("http://127.0.0.1:1234/v1/models", timeout=2)
            if response.status_code == 200:
                return "lmstudio", "http://127.0.0.1:1234"
        except:
            pass
        
        # Try Ollama
        try:
            response = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
            if response.status_code == 200:
                return "ollama", "http://127.0.0.1:11434"
        except:
            pass
        
        # Default to LM Studio if neither works
        return "lmstudio", "http://127.0.0.1:1234"

    def list_images(self, directory):
        """List all image files in directory"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp',
                          '.tiff', '.tif', '.heic', '.heif', '.avif', '.jfif'}

        images = []
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file)
                if ext.lower() in image_extensions:
                    images.append(file_path)

        return sorted(images)

    def get_image_base64(self, image_path, max_size=512):
        """Read image, optionally resize for speed, and convert to base64"""
        from PIL import Image
        import io

        # Open and potentially resize image
        with Image.open(image_path) as img:
            # Convert RGBA to RGB if needed
            if img.mode == 'RGBA':
                img = img.convert('RGB')

            # Resize if larger than max_size (for speed)
            if max_size and (img.width > max_size or img.height > max_size):
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

            # Convert to bytes
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return image_data, 'image/jpeg'

    def parse_json_response(self, text):
        """Extract JSON from response, handling various formats"""
        # Try direct JSON parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON in code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find any JSON object
        json_match = re.search(r'\{[^{}]*"category"[^{}]*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    def analyze_image_single(self, image_path, prompt, valid_categories):
        """Analyze a single image"""
        try:
            # Load image (will be resized based on image_max_size)
            image_data, media_type = self.get_image_base64(image_path, self.image_max_size)

            if self.api_type == "lmstudio":
                # LM Studio format
                messages = [
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{image_data}"
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ]

                response = requests.post(
                    self.api_endpoint,
                    json={
                        "messages": messages,
                        "max_tokens": 200,
                        "temperature": 0.3
                    },
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()['choices'][0]['message']['content']
            
            elif self.api_type == "ollama":
                # Ollama format
                messages = [
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_data]
                    }
                ]
                
                response = requests.post(
                    self.api_endpoint,
                    json={
                        "model": self.model_name,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "temperature": 0.3,
                            "num_predict": 200
                        }
                    },
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()['message']['content']

            # Try to parse JSON response
            parsed = self.parse_json_response(result)

            if parsed and 'category' in parsed:
                category = parsed['category'].strip().lower().replace(' ', '_')
                reasoning = parsed.get('reasoning', 'No reasoning provided')

                # Validate category
                if category in valid_categories:
                    return category, reasoning

                # Try to find valid category in the response
                for valid_cat in valid_categories:
                    if valid_cat in category:
                        return valid_cat, reasoning

                return 'other', reasoning
            else:
                # Fallback: try to extract category from plain text
                result_lower = result.strip().lower().replace(' ', '_')
                for category in valid_categories:
                    if category in result_lower:
                        return category, "Classification without structured reasoning"

                return 'other', f"Could not parse response: {result[:100]}"

        except Exception as e:
            return 'error', f"Error: {str(e)}"

    def analyze_images(self, image_paths, prompt, valid_categories):
        """Analyze multiple images sequentially"""
        results = {}

        print(f"  Total images to process: {len(image_paths)}\n")

        start_time = time.time()

        for i, image_path in enumerate(image_paths, 1):
            category, reasoning = self.analyze_image_single(image_path, prompt, valid_categories)
            results[image_path] = {
                'category': category,
                'reasoning': reasoning
            }

            # Show progress
            elapsed = time.time() - start_time
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(image_paths) - i) / rate if rate > 0 else 0

            # Format output based on verbose mode
            if self.verbose:
                # Show reasoning inline (truncated)
                reasoning_short = reasoning[:60] + "..." if len(reasoning) > 60 else reasoning
                print(f"  [{i}/{len(image_paths)}] {os.path.basename(image_path)[:30]:30s} → {category:15s}")
                print(f"      ↳ {reasoning_short}")
            else:
                print(f"  [{i}/{len(image_paths)}] {os.path.basename(image_path)[:40]:40s} → {category:15s} "
                      f"({rate:.1f} img/s, ETA: {eta:.0f}s)")

        elapsed = time.time() - start_time
        print(f"\n  ✓ Completed in {elapsed:.1f} seconds ({len(image_paths)/elapsed:.1f} images/sec)")

        return results

    def create_folders(self, base_directory, categories):
        """Create category folders"""
        created = []
        for category in categories:
            folder_path = os.path.join(base_directory, category)
            os.makedirs(folder_path, exist_ok=True)
            created.append(folder_path)
        return created

    def move_image(self, image_path, base_directory, category):
        """Move image to category folder"""
        target_folder = os.path.join(base_directory, category)
        os.makedirs(target_folder, exist_ok=True)

        filename = os.path.basename(image_path)
        target_path = os.path.join(target_folder, filename)

        # Handle duplicates
        if os.path.exists(target_path):
            base, ext = os.path.splitext(filename)
            counter = 1
            while os.path.exists(target_path):
                filename = f"{base}_{counter}{ext}"
                target_path = os.path.join(target_folder, filename)
                counter += 1

        shutil.move(image_path, target_path)
        return target_path

    def rename_image(self, image_path, category):
        """Rename image with category prefix"""
        directory = os.path.dirname(image_path)
        filename = os.path.basename(image_path)
        base, ext = os.path.splitext(filename)

        new_filename = f"{category}_{base}{ext}"
        new_path = os.path.join(directory, new_filename)

        # Handle duplicates
        if os.path.exists(new_path):
            counter = 1
            while os.path.exists(new_path):
                new_filename = f"{category}_{base}_{counter}{ext}"
                new_path = os.path.join(directory, new_filename)
                counter += 1

        os.rename(image_path, new_path)
        return new_path

    def save_sort_record(self, directory, sorting_criteria, results, rename_mode=False):
        """Save sorting operation for potential rollback"""
        record = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'directory': directory,
            'sorting_criteria': sorting_criteria,
            'rename_mode': rename_mode,
            'moves': []
        }

        for image_path, data in results.items():
            record['moves'].append({
                'original_path': image_path,
                'category': data['category'],
                'reasoning': data['reasoning']
            })

        record_file = os.path.join(directory, '.sort_record.json')
        with open(record_file, 'w') as f:
            json.dump(record, f, indent=2)

        # Also save detailed analysis
        analysis_file = os.path.join(directory, 'sort_analysis.json')
        with open(analysis_file, 'w') as f:
            json.dump(results, f, indent=2)

        return record_file

    def rollback_sort(self, directory):
        """Rollback a previous sort operation"""
        record_file = os.path.join(directory, '.sort_record.json')

        if not os.path.exists(record_file):
            print(f"\n❌ No sort record found in {directory}")
            print("   Only folders that have been sorted can be rolled back.")
            return

        with open(record_file, 'r') as f:
            record = json.load(f)

        print("\n" + "="*70)
        print(f"Found sort from: {record['timestamp']}")
        print(f"Description: {record['sorting_criteria']['description']}")
        print(f"Mode: {'Rename' if record['rename_mode'] else 'Move to folders'}")
        print(f"Files affected: {len(record['moves'])}")

        confirm = input("\nRollback this sort? (y/n): ").strip().lower()
        if confirm != 'y':
            print("Cancelled.")
            return

        print("\nRolling back...")
        success_count = 0
        error_count = 0

        if record['rename_mode']:
            # Rollback renames
            for move in record['moves']:
                original_path = move['original_path']
                directory_path = os.path.dirname(original_path)
                original_filename = os.path.basename(original_path)

                # Find the renamed file (it has category prefix)
                category = move['category']
                base, ext = os.path.splitext(original_filename)
                renamed_filename = f"{category}_{base}{ext}"
                renamed_path = os.path.join(directory_path, renamed_filename)

                # Try with counter suffix if exact match doesn't exist
                if not os.path.exists(renamed_path):
                    for i in range(1, 100):
                        test_filename = f"{category}_{base}_{i}{ext}"
                        test_path = os.path.join(directory_path, test_filename)
                        if os.path.exists(test_path):
                            renamed_path = test_path
                            break

                if os.path.exists(renamed_path):
                    try:
                        os.rename(renamed_path, original_path)
                        success_count += 1
                    except Exception as e:
                        print(f"  ❌ Error reverting {renamed_filename}: {e}")
                        error_count += 1
                else:
                    print(f"  ⚠️ Could not find renamed file for {original_filename}")
                    error_count += 1
        else:
            # Rollback moves
            for move in record['moves']:
                original_path = move['original_path']
                category = move['category']

                # The file should now be in category subfolder
                filename = os.path.basename(original_path)
                current_path = os.path.join(directory, category, filename)

                # Try with counter suffix if exact match doesn't exist
                if not os.path.exists(current_path):
                    base, ext = os.path.splitext(filename)
                    for i in range(1, 100):
                        test_filename = f"{base}_{i}{ext}"
                        test_path = os.path.join(directory, category, test_filename)
                        if os.path.exists(test_path):
                            current_path = test_path
                            break

                if os.path.exists(current_path):
                    try:
                        shutil.move(current_path, original_path)
                        success_count += 1
                    except Exception as e:
                        print(f"  ❌ Error moving back {filename}: {e}")
                        error_count += 1
                else:
                    print(f"  ⚠️ Could not find {filename} in {category} folder")
                    error_count += 1

            # Remove empty category folders
            for category in record['sorting_criteria']['categories']:
                category_path = os.path.join(directory, category)
                if os.path.exists(category_path) and os.path.isdir(category_path):
                    if not os.listdir(category_path):
                        os.rmdir(category_path)
                        print(f"  Removed empty folder: {category}")

        print(f"\n✓ Rollback complete!")
        print(f"  Successfully restored: {success_count} files")
        if error_count > 0:
            print(f"  Errors: {error_count} files")

        # Remove record files
        os.remove(record_file)
        analysis_file = os.path.join(directory, 'sort_analysis.json')
        if os.path.exists(analysis_file):
            os.remove(analysis_file)

    def sort_images(self, directory, sorting_criteria, rename_mode=False):
        """Main sorting function"""
        print("\n" + "="*70)
        print("Analyzing Images")
        print("="*70)

        # List images
        images = self.list_images(directory)

        if not images:
            print(f"\n❌ No images found in {directory}")
            return

        print(f"\nFound {len(images)} images to analyze")

        # Analyze images
        results = self.analyze_images(
            images,
            sorting_criteria['prompt'],
            sorting_criteria['categories']
        )

        # Show summary
        print("\n" + "="*70)
        print("Classification Summary")
        print("="*70)
        category_counts = {}
        for data in results.values():
            cat = data['category']
            category_counts[cat] = category_counts.get(cat, 0) + 1

        for category in sorted(category_counts.keys()):
            count = category_counts[category]
            print(f"  {category:20s}: {count:4d} images")

        # Check if filter mode and warn about unmatched
        if sorting_criteria.get('filter_mode') and 'no_match' in category_counts:
            no_match_count = category_counts['no_match']
            print(f"\n⚠️ {no_match_count} images did not match any filter criteria")
            print("   These will be moved to 'no_match' folder (or renamed with 'no_match_' prefix)")

        # Organize images
        print("\n" + "="*70)
        print("Organizing Images")
        print("="*70)

        if rename_mode:
            print("\nRenaming files with category prefixes...")
            for image_path, data in results.items():
                category = data['category']
                new_path = self.rename_image(image_path, category)
                print(f"  ✓ {os.path.basename(image_path)} → {os.path.basename(new_path)}")
        else:
            # Create folders
            self.create_folders(directory, sorting_criteria['categories'])

            # Move images
            print("\nMoving images to category folders...")
            for image_path, data in results.items():
                category = data['category']
                new_path = self.move_image(image_path, directory, category)
                print(f"  ✓ {os.path.basename(image_path)} → {category}/")

        # Save record for rollback
        record_file = self.save_sort_record(directory, sorting_criteria, results, rename_mode)

        print("\n" + "="*70)
        print("✓ Sorting Complete!")
        print("="*70)
        print(f"\nDetailed analysis saved to: {os.path.join(directory, 'sort_analysis.json')}")
        print(f"To undo this sort, use the rollback option with this folder path.")

def get_sorting_criteria():
    """Interactive menu for selecting sorting criteria"""
    print("\n" + "="*70)
    print("Choose Sorting Method")
    print("="*70)

    print("""
Select how you want to sort your images:

1.  By Clothing Color (red, blue, green, etc.)
2.  By Clothing Type (shirt, pants, dress, shoes, etc.)
3.  By Gender (male, female, unisex)
4.  By Age Group (baby, child, teen, adult)
5.  By Style (casual, formal, sportswear, vintage, etc.)
6.  By Season (summer, winter, spring, fall)
7.  By Pattern (solid, striped, floral, geometric, etc.)
8.  By Material Type (cotton, denim, leather, silk, etc.)
9.  Content Filter (isolate specific items from a mixed collection)
10. Custom (build your own criteria)
11. Custom from file (load criteria from JSON file)
    """)

    choice = input("Enter your choice (1-11): ").strip()

    # Preset options (1-9)
    if choice == '1':
        categories = ['red', 'blue', 'green', 'yellow', 'black', 'white', 'gray', 'pink', 'purple', 'orange', 'brown', 'multicolor', 'other']
        prompt = """Look at this clothing image and determine its PRIMARY COLOR.

Respond with ONLY valid JSON in this exact format:
{"category": "color_name", "reasoning": "brief explanation of the dominant color"}

Valid color_name values: red, blue, green, yellow, black, white, gray, pink, purple, orange, brown, multicolor, other

Example response:
{"category": "blue", "reasoning": "The garment is predominantly blue with minor white accents"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by primary color"
        }

    elif choice == '2':
        categories = ['shirt', 'pants', 'dress', 'shoes', 'jacket', 'shorts', 'skirt', 'sweater', 'coat', 'accessories', 'underwear', 'other']
        prompt = """Look at this clothing image and determine the PRIMARY GARMENT TYPE.

Respond with ONLY valid JSON in this exact format:
{"category": "garment_type", "reasoning": "brief description of what you see"}

Valid garment_type values: shirt, pants, dress, shoes, jacket, shorts, skirt, sweater, coat, accessories, underwear, other

Example response:
{"category": "shirt", "reasoning": "This is a long-sleeve button-up shirt"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by garment type"
        }

    elif choice == '3':
        categories = ['male', 'female', 'unisex', 'other']
        prompt = """Look at this clothing image and determine if it's designed for MALE, FEMALE, or UNISEX wear.

Respond with ONLY valid JSON in this exact format:
{"category": "gender_category", "reasoning": "brief explanation of styling cues"}

Valid gender_category values: male, female, unisex, other

Example response:
{"category": "female", "reasoning": "Feminine cut and styling typical of women's fashion"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by gender"
        }

    elif choice == '4':
        categories = ['baby', 'child', 'teen', 'adult', 'other']
        prompt = """Look at this clothing image and determine the AGE GROUP it's designed for.

Respond with ONLY valid JSON in this exact format:
{"category": "age_group", "reasoning": "brief explanation of size/style indicators"}

Valid age_group values: baby, child, teen, adult, other

Example response:
{"category": "child", "reasoning": "Small size and playful design typical of children's clothing"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by age group"
        }

    elif choice == '5':
        categories = ['casual', 'formal', 'sportswear', 'vintage', 'streetwear', 'bohemian', 'preppy', 'other']
        prompt = """Look at this clothing image and determine its FASHION STYLE.

Respond with ONLY valid JSON in this exact format:
{"category": "style_type", "reasoning": "brief description of style characteristics"}

Valid style_type values: casual, formal, sportswear, vintage, streetwear, bohemian, preppy, other

Example response:
{"category": "formal", "reasoning": "Structured tailoring and refined details indicate formal wear"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by style"
        }

    elif choice == '6':
        categories = ['summer', 'winter', 'spring', 'fall', 'allseason', 'other']
        prompt = """Look at this clothing image and determine which SEASON it's most appropriate for.

Respond with ONLY valid JSON in this exact format:
{"category": "season", "reasoning": "brief explanation of seasonal appropriateness"}

Valid season values: summer, winter, spring, fall, allseason, other

Example response:
{"category": "winter", "reasoning": "Heavy material and insulation designed for cold weather"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by season"
        }

    elif choice == '7':
        categories = ['solid', 'striped', 'floral', 'geometric', 'plaid', 'polka_dot', 'animal_print', 'abstract', 'other']
        prompt = """Look at this clothing image and determine its PRIMARY PATTERN.

Respond with ONLY valid JSON in this exact format:
{"category": "pattern_type", "reasoning": "brief description of the pattern"}

Valid pattern_type values: solid, striped, floral, geometric, plaid, polka_dot, animal_print, abstract, other

Example response:
{"category": "striped", "reasoning": "The garment features horizontal stripes"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by pattern"
        }

    elif choice == '8':
        categories = ['cotton', 'denim', 'leather', 'silk', 'wool', 'polyester', 'linen', 'synthetic', 'mixed', 'other']
        prompt = """Look at this clothing image and determine the PRIMARY MATERIAL TYPE based on visual appearance.

Respond with ONLY valid JSON in this exact format:
{"category": "material_type", "reasoning": "brief explanation of material characteristics observed"}

Valid material_type values: cotton, denim, leather, silk, wool, polyester, linen, synthetic, mixed, other

Example response:
{"category": "denim", "reasoning": "Characteristic texture and appearance of denim fabric"}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": "clothing by material"
        }

    elif choice == '9':
        # Filter mode - user specifies what to look for
        print("\n" + "="*70)
        print("Content Filter Mode")
        print("="*70)
        print("\nThis mode helps you isolate specific items from a mixed collection.")
        print("Images matching your criteria will be separated from those that don't.")
        print("\nExamples:")
        print("  • Find all red items: 'red'")
        print("  • Find dresses only: 'dress'")
        print("  • Find multiple types: 'shirt, jacket, sweater'")

        filter_input = input("\nWhat should I look for? (comma-separated): ").strip()

        if not filter_input:
            print("\n⚠️ No filters specified. Please try again.")
            return get_sorting_criteria()

        # Parse filters
        filters = [f.strip().lower().replace(' ', '_') for f in filter_input.split(',')]
        filters = [f for f in filters if f]  # Remove empty strings

        if not filters:
            print("\n⚠️ No valid filters specified. Please try again.")
            return get_sorting_criteria()

        print(f"\n✓ Will filter for: {', '.join(filters)}")

        prompt = f"""Look at this clothing image and determine if it contains ANY of these items: {', '.join(filters)}

Respond with ONLY valid JSON in this exact format:
{{"category": "category_name", "reasoning": "brief explanation of what you observed"}}

If it matches one of the filters, use that as category_name.
If it does NOT match any filter, use "no_match" as category_name.

Valid category_name values: {', '.join(filters + ['no_match'])}

Example response if matching:
{{"category": "{filters[0]}", "reasoning": "Image contains {filters[0]} as requested"}}

Example response if not matching:
{{"category": "no_match", "reasoning": "Does not contain any of the specified items"}}"""

        return {
            "prompt": prompt,
            "categories": filters + ['no_match'],
            "description": f"filter for: {', '.join(filters)}",
            "filter_mode": True,
            "target_filters": filters
        }

    elif choice == '10':
        # Custom mode - user builds their own
        print("\n" + "="*70)
        print("Custom Sorting Criteria")
        print("="*70)

        # Get categories
        print("\nStep 1: Define your categories")
        print("Enter category names separated by commas.")
        print("Example: vintage, modern, retro, minimalist")

        categories_input = input("\nYour categories: ").strip()

        if not categories_input:
            print("\n⚠️ No categories specified. Please try again.")
            return get_sorting_criteria()

        categories = [c.strip().lower().replace(' ', '_') for c in categories_input.split(',')]
        categories = [c for c in categories if c]  # Remove empty strings

        if not categories:
            print("\n⚠️ No valid categories specified. Please try again.")
            return get_sorting_criteria()

        # Add 'other' as fallback
        if 'other' not in categories:
            categories.append('other')

        print(f"\n✓ Categories: {', '.join(categories)}")

        # Get description/instructions
        print("\nStep 2: Describe what defines each category")
        print("Give clear instructions for how to classify images.")
        print("Example: 'Classify by design era. Vintage = before 1980, Modern = after 2000'")

        instructions = input("\nYour instructions: ").strip()

        if not instructions:
            print("\n⚠️ No instructions provided. Please try again.")
            return get_sorting_criteria()

        # Build prompt
        prompt = f"""{instructions}

Respond with ONLY valid JSON in this exact format:
{{"category": "category_name", "reasoning": "brief explanation of your classification"}}

Valid category_name values: {', '.join(categories)}

Example response:
{{"category": "{categories[0]}", "reasoning": "This item matches the criteria for {categories[0]}"}}"""

        return {
            "prompt": prompt,
            "categories": categories,
            "description": f"custom: {instructions[:50]}..."
        }

    elif choice == '11':
        # Load custom criteria from file
        print("\n" + "="*70)
        print("Load Custom Criteria from File")
        print("="*70)
        print("\nProvide a JSON file with the following structure:")
        print("""{
  "categories": ["category1", "category2", "category3"],
  "instructions": "Description of how to classify images",
  "description": "Short description of this sorting scheme"
}""")
        
        file_path = input("\nEnter path to JSON file: ").strip().strip('"').strip("'")
        
        if not os.path.exists(file_path):
            print(f"\n❌ File not found: {file_path}")
            return get_sorting_criteria()
        
        try:
            with open(file_path, 'r') as f:
                custom_config = json.load(f)
            
            # Validate structure
            if 'categories' not in custom_config or 'instructions' not in custom_config:
                print("\n❌ Invalid file format. Must contain 'categories' and 'instructions' fields.")
                return get_sorting_criteria()
            
            categories = custom_config['categories']
            instructions = custom_config['instructions']
            description = custom_config.get('description', 'custom from file')
            
            # Add 'other' if not present
            if 'other' not in categories:
                categories.append('other')
            
            # Build prompt
            prompt = f"""{instructions}

Respond with ONLY valid JSON in this exact format:
{{"category": "category_name", "reasoning": "brief explanation of your classification"}}

Valid category_name values: {', '.join(categories)}

Example response:
{{"category": "{categories[0]}", "reasoning": "This item matches the criteria for {categories[0]}"}}"""

            print(f"\n✓ Loaded criteria from file")
            print(f"  Categories: {', '.join(categories)}")
            print(f"  Description: {description}")
            
            return {
                "prompt": prompt,
                "categories": categories,
                "description": description
            }
            
        except json.JSONDecodeError as e:
            print(f"\n❌ Error parsing JSON file: {e}")
            return get_sorting_criteria()
        except Exception as e:
            print(f"\n❌ Error reading file: {e}")
            return get_sorting_criteria()

    else:
        print("\n⚠️ Invalid choice. Please try again.")
        return get_sorting_criteria()

def get_image_size():
    """Ask user for image size optimization"""
    print("\n" + "="*70)
    print("Image Size Optimization")
    print("="*70)
    print("\nSmaller images = faster processing (but slightly less accurate)")
    print("\nOptions:")
    print("  1. Original size (slowest, most accurate)")
    print("  2. 1024px max (good balance)")
    print("  3. 512px max (2x faster, recommended)")
    print("  4. 256px max (fastest, may reduce accuracy)")

    size_input = input("\nChoose option (press Enter for 512px): ").strip()

    size_map = {
        '1': None,
        '2': 1024,
        '3': 512,
        '4': 256,
        '': 512
    }

    size = size_map.get(size_input, 512)

    if size:
        print(f"  → Images will be resized to max {size}px for analysis")
    else:
        print(f"  → Using original image sizes")

    return size

def get_system_prompt():
    """Ask user for optional custom system prompt"""
    print("\n" + "="*70)
    print("System Prompt (Optional)")
    print("="*70)
    print("\nA system prompt helps guide the model's behavior.")
    print("\nExamples:")
    print("  • 'You are an expert fashion analyst'")
    print("  • 'Focus on the most prominent clothing item'")
    print("  • 'Be very precise and conservative in categorization'")
    print("\nDefault: 'You are a precise image classification assistant.'")

    custom_prompt = input("\nEnter custom system prompt (or press Enter for default): ").strip()

    if custom_prompt:
        print(f"  → Using custom system prompt")
        return custom_prompt
    else:
        print(f"  → Using default system prompt")
        return "You are a precise image classification assistant. Analyze images carefully and respond with only the requested format."

def get_verbose_mode():
    """Ask user if they want verbose output with reasoning"""
    print("\n" + "="*70)
    print("Verbose Mode")
    print("="*70)
    print("\nShow classification reasoning during processing?")
    print("  • ON: See why each image was classified (more output)")
    print("  • OFF: See only progress bar (cleaner, default)")
    print("\nNote: Full analysis is always saved to sort_analysis.json")

    verbose_input = input("\nVerbose mode? (y/n, press Enter for n): ").strip().lower()

    verbose = verbose_input == 'y'

    if verbose:
        print(f"  → Verbose mode ON")
    else:
        print(f"  → Verbose mode OFF")

    return verbose

def check_api_and_select_model():
    """Check API availability and let user select model"""
    print("\n" + "="*70)
    print("Checking API connections...")
    print("="*70)
    
    available_apis = []
    
    # Check LM Studio
    try:
        response = requests.get("http://127.0.0.1:1234/v1/models", timeout=2)
        if response.status_code == 200:
            models = response.json()
            if models.get('data'):
                available_apis.append({
                    'type': 'lmstudio',
                    'url': 'http://127.0.0.1:1234',
                    'models': [m['id'] for m in models['data']]
                })
                print("✓ LM Studio detected")
    except:
        pass
    
    # Check Ollama
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json()
            if models.get('models'):
                available_apis.append({
                    'type': 'ollama',
                    'url': 'http://127.0.0.1:11434',
                    'models': [m['name'] for m in models['models']]
                })
                print("✓ Ollama detected")
    except:
        pass
    
    if not available_apis:
        print("\n❌ No API servers detected!")
        print("\nMake sure either:")
        print("  • LM Studio is running at http://127.0.0.1:1234 with a model loaded, OR")
        print("  • Ollama is running at http://127.0.0.1:11434 with models installed")
        sys.exit(1)
    
    # If only one API available, use it
    if len(available_apis) == 1:
        api = available_apis[0]
        print(f"\nUsing {api['type'].upper()}")
    else:
        # Let user choose
        print("\nMultiple APIs detected. Choose one:")
        for i, api in enumerate(available_apis, 1):
            print(f"  {i}. {api['type'].upper()} ({len(api['models'])} models)")
        
        choice = input(f"\nSelect API (1-{len(available_apis)}): ").strip()
        try:
            api = available_apis[int(choice) - 1]
        except (ValueError, IndexError):
            api = available_apis[0]
            print(f"Invalid choice, using {api['type'].upper()}")
    
    # Show available models
    print(f"\nAvailable models in {api['type'].upper()}:")
    for i, model in enumerate(api['models'], 1):
        print(f"  {i}. {model}")
    
    # Let user select model
    if len(api['models']) == 1:
        selected_model = api['models'][0]
        print(f"\nUsing: {selected_model}")
    else:
        choice = input(f"\nSelect model (1-{len(api['models'])}, or press Enter for first): ").strip()
        try:
            if choice:
                selected_model = api['models'][int(choice) - 1]
            else:
                selected_model = api['models'][0]
        except (ValueError, IndexError):
            selected_model = api['models'][0]
        print(f"Using: {selected_model}")
    
    return api['type'], api['url'], selected_model

def main():
    print("\n" + "="*70)
    print("  Image Sorter with AI Vision (LM Studio / Ollama)")
    print("="*70)

    # Check API and select model
    api_type, api_url, model_name = check_api_and_select_model()

    # Get image size optimization
    image_size = get_image_size()

    # Get system prompt
    system_prompt = get_system_prompt()

    # Get verbose mode
    verbose = get_verbose_mode()

    # Create sorter instance
    sorter = ImageSorter(
        api_type=api_type,
        api_url=api_url,
        model_name=model_name,
        image_max_size=image_size,
        system_prompt=system_prompt,
        verbose=verbose
    )

    # Main loop for processing multiple folders
    while True:
        print("\n" + "="*70)
        print("  New Sorting Task")
        print("="*70)

        # Get directory
        print("\nOptions:")
        print("  • Enter folder path to sort")
        print("  • Type 'r' to rollback a previous sort")
        print("  • Type 'q' to quit")

        user_input = input("\nYour choice: ").strip()

        # Check if user wants to quit
        if user_input.lower() == 'q':
            print("\n👋 Goodbye!")
            break

        # Check if user wants to rollback
        if user_input.lower() == 'r':
            rollback_dir = input("Enter folder path to rollback: ").strip()
            rollback_dir = rollback_dir.strip('"').strip("'").strip()
            if os.path.exists(rollback_dir) and os.path.isdir(rollback_dir):
                sorter.rollback_sort(rollback_dir)
            else:
                print("❌ Invalid directory")
            continue

        directory = user_input

        # Handle drag-and-drop quotes or spaces
        directory = directory.strip('"').strip("'").strip()

        # Validate directory
        if not os.path.exists(directory):
            print(f"\n❌ Error: Directory '{directory}' does not exist")
            continue

        if not os.path.isdir(directory):
            print(f"\n❌ Error: '{directory}' is not a directory")
            continue

        # Get sorting criteria
        sorting_criteria = get_sorting_criteria()

        # Ask user which mode to use
        print("\n" + "="*70)
        print("Choose sorting mode:")
        print("="*70)
        print("\nHow would you like to organize the images?")
        print("  1. Move to subfolders (e.g., images/red/, images/blue/)")
        print("  2. Rename with category prefix (e.g., red_photo1.jpg, blue_photo2.jpg)")
        
        mode_choice = input("\nEnter your choice (1-2, press Enter for 1): ").strip()
        
        if mode_choice == "2":
            rename_mode = True
            action_text = "rename files"
        else:
            rename_mode = False
            action_text = "move files into subfolders"

        # Confirm before starting
        print("\n" + "="*70)
        confirm = input(f"\nReady to sort images? This will {action_text}. (y/n): ").strip().lower()
        if confirm != 'y':
            print("Cancelled. Starting over...")
            continue

        # Run sorter
        sorter.sort_images(directory, sorting_criteria, rename_mode=rename_mode)

        # Ask if user wants to sort another folder
        print("\n" + "="*70)
        another = input("\nSort another folder? (y/n): ").strip().lower()
        if another != 'y':
            print("\n👋 Goodbye!")
            break

if __name__ == "__main__":
    main()
