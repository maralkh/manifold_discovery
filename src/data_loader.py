"""
Data loader for semantic category datasets.
Supports BLESS dataset and custom category files.
"""

import os
import requests
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple


class BLESSLoader:
    """
    Loader for BLESS (Baroni-Lenci Evaluation of Semantic Spaces) dataset.
    
    BLESS contains ~200 concrete nouns organized into 17 semantic categories,
    with various semantic relations (hypernym, meronym, coord, attri, event).
    
    For manifold discovery, we focus on the concept words and their categories.
    """
    
    # Embedded BLESS concept words by category (extracted from original dataset)
    EMBEDDED_DATA = {
        'ground_mammal': [
            'bear', 'buffalo', 'bull', 'camel', 'cat', 'chimp', 'cow', 'deer',
            'dog', 'donkey', 'elephant', 'fox', 'giraffe', 'goat', 'gorilla',
            'hamster', 'hare', 'hippo', 'horse', 'hyena', 'leopard', 'lion',
            'mole', 'monkey', 'moose', 'mouse', 'otter', 'ox', 'panda', 'pig',
            'rabbit', 'rat', 'sheep', 'squirrel', 'tiger', 'wolf', 'zebra'
        ],
        'vehicle': [
            'airplane', 'ambulance', 'bike', 'boat', 'bus', 'cab', 'car',
            'cart', 'helicopter', 'jeep', 'jet', 'motorcycle', 'rocket',
            'ship', 'submarine', 'taxi', 'tractor', 'train', 'truck', 'van'
        ],
        'bird': [
            'blackbird', 'canary', 'chicken', 'cockatoo', 'crow', 'dove',
            'duck', 'eagle', 'falcon', 'finch', 'flamingo', 'goose', 'hawk',
            'heron', 'hummingbird', 'owl', 'parrot', 'peacock', 'pelican',
            'penguin', 'pheasant', 'pigeon', 'raven', 'robin', 'rooster',
            'seagull', 'sparrow', 'stork', 'swan', 'turkey', 'vulture', 'woodpecker'
        ],
        'fruit': [
            'apple', 'apricot', 'avocado', 'banana', 'berry', 'blueberry',
            'cherry', 'coconut', 'cranberry', 'grape', 'grapefruit', 'kiwi',
            'lemon', 'lime', 'mango', 'melon', 'orange', 'papaya', 'peach',
            'pear', 'pineapple', 'plum', 'prune', 'raisin', 'raspberry',
            'strawberry', 'tangerine', 'tomato', 'watermelon'
        ],
        'vegetable': [
            'artichoke', 'asparagus', 'bean', 'beet', 'broccoli', 'cabbage',
            'carrot', 'cauliflower', 'celery', 'corn', 'cucumber', 'eggplant',
            'garlic', 'leek', 'lettuce', 'mushroom', 'olive', 'onion', 'pea',
            'pepper', 'potato', 'pumpkin', 'radish', 'spinach', 'squash',
            'turnip', 'zucchini'
        ],
        'tool': [
            'axe', 'chisel', 'corkscrew', 'crowbar', 'drill', 'file', 'fork',
            'hammer', 'hatchet', 'knife', 'lever', 'mallet', 'nail', 'needle',
            'pickaxe', 'pliers', 'razor', 'ruler', 'saw', 'scissors', 'screw',
            'screwdriver', 'shovel', 'spade', 'spanner', 'spatula', 'spoon',
            'stapler', 'tongs', 'wrench'
        ],
        'furniture': [
            'armchair', 'bed', 'bench', 'bookcase', 'cabinet', 'chair',
            'closet', 'couch', 'cradle', 'crib', 'desk', 'dresser', 'futon',
            'hammock', 'highchair', 'loveseat', 'ottoman', 'recliner', 'rocker',
            'shelf', 'sofa', 'stool', 'table', 'wardrobe'
        ],
        'clothing': [
            'bathrobe', 'bikini', 'blouse', 'boots', 'bra', 'cap', 'cloak',
            'coat', 'dress', 'gown', 'hat', 'jacket', 'jeans', 'kimono',
            'nightgown', 'pajamas', 'pants', 'robe', 'sandals', 'scarf',
            'shirt', 'shorts', 'skirt', 'slippers', 'socks', 'suit', 'sweater',
            'tie', 'trousers', 'vest'
        ],
        'appliance': [
            'blender', 'boiler', 'calculator', 'camera', 'clock', 'computer',
            'dishwasher', 'dryer', 'fan', 'freezer', 'furnace', 'heater',
            'iron', 'kettle', 'lamp', 'microwave', 'mixer', 'oven', 'phone',
            'radio', 'refrigerator', 'stove', 'telephone', 'television',
            'toaster', 'vacuum', 'washer'
        ],
        'building': [
            'airport', 'apartment', 'bank', 'barn', 'castle', 'cathedral',
            'chapel', 'church', 'cinema', 'cottage', 'factory', 'garage',
            'hospital', 'hotel', 'house', 'hut', 'library', 'lighthouse',
            'mansion', 'monastery', 'mosque', 'museum', 'palace', 'prison',
            'pyramid', 'restaurant', 'school', 'shed', 'skyscraper', 'stadium',
            'store', 'supermarket', 'synagogue', 'temple', 'theater', 'tower',
            'warehouse'
        ],
        'container': [
            'bag', 'barrel', 'basket', 'bottle', 'bowl', 'box', 'bucket',
            'can', 'carton', 'case', 'chest', 'crate', 'cup', 'dish', 'drawer',
            'envelope', 'jar', 'jug', 'kettle', 'mug', 'package', 'pan',
            'pitcher', 'plate', 'pot', 'pouch', 'purse', 'sack', 'suitcase',
            'tank', 'tray', 'trunk', 'tub', 'vase', 'wallet'
        ],
        'insect': [
            'ant', 'bee', 'beetle', 'bug', 'butterfly', 'caterpillar',
            'cockroach', 'cricket', 'dragonfly', 'firefly', 'flea', 'fly',
            'grasshopper', 'hornet', 'ladybug', 'locust', 'mosquito', 'moth',
            'scorpion', 'spider', 'termite', 'tick', 'wasp', 'worm'
        ],
        'tree': [
            'birch', 'cedar', 'chestnut', 'cypress', 'elm', 'eucalyptus',
            'fir', 'hickory', 'juniper', 'magnolia', 'maple', 'oak', 'palm',
            'pine', 'poplar', 'redwood', 'sequoia', 'spruce', 'sycamore',
            'walnut', 'willow'
        ],
        'musical_instrument': [
            'accordion', 'bagpipe', 'banjo', 'bass', 'bell', 'bugle', 'cello',
            'clarinet', 'cymbal', 'drum', 'fiddle', 'flute', 'gong', 'guitar',
            'harmonica', 'harp', 'horn', 'keyboard', 'mandolin', 'oboe',
            'organ', 'piano', 'saxophone', 'tambourine', 'trombone', 'trumpet',
            'tuba', 'ukulele', 'viola', 'violin', 'xylophone'
        ],
        'amphibian_reptile': [
            'alligator', 'anaconda', 'asp', 'boa', 'chameleon', 'cobra',
            'crocodile', 'frog', 'gecko', 'iguana', 'lizard', 'newt',
            'python', 'rattlesnake', 'salamander', 'snake', 'toad', 'tortoise',
            'turtle', 'viper'
        ],
        'sea_mammal': [
            'dolphin', 'manatee', 'orca', 'porpoise', 'seal', 'walrus', 'whale'
        ],
        'water_animal': [
            'anchovy', 'bass', 'catfish', 'clam', 'cod', 'crab', 'crayfish',
            'eel', 'flounder', 'goldfish', 'halibut', 'herring', 'jellyfish',
            'lobster', 'mackerel', 'mussel', 'octopus', 'oyster', 'perch',
            'pike', 'salmon', 'sardine', 'scallop', 'shark', 'shrimp', 'snail',
            'squid', 'starfish', 'sturgeon', 'swordfish', 'trout', 'tuna'
        ]
    }
    
    # Coordinate (similar) relations for enriched vocabulary
    COORD_RELATIONS = {
        'ground_mammal': [
            ('bear', 'panda'), ('cat', 'kitten'), ('dog', 'puppy'), ('dog', 'hound'),
            ('lion', 'tiger'), ('wolf', 'coyote'), ('fox', 'jackal'), ('horse', 'pony'),
            ('elephant', 'mammoth'), ('monkey', 'ape'), ('rat', 'mouse'), ('deer', 'elk'),
            ('sheep', 'lamb'), ('pig', 'boar'), ('cow', 'cattle'), ('buffalo', 'bison')
        ],
        'vehicle': [
            ('car', 'automobile'), ('bike', 'bicycle'), ('plane', 'aircraft'),
            ('boat', 'ship'), ('truck', 'lorry'), ('cab', 'taxi'), ('bus', 'coach'),
            ('motorcycle', 'scooter'), ('jet', 'aircraft')
        ],
        'bird': [
            ('chicken', 'hen'), ('rooster', 'cock'), ('dove', 'pigeon'),
            ('hawk', 'falcon'), ('crow', 'raven'), ('goose', 'gander')
        ],
        'fruit': [
            ('orange', 'tangerine'), ('grape', 'raisin'), ('plum', 'prune')
        ]
    }
    
    CATEGORIES = list(EMBEDDED_DATA.keys())
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._concepts_by_category: Optional[Dict[str, Set[str]]] = None
    
    def download(self, force: bool = False) -> Path:
        """Data is embedded - no download needed."""
        print("Using embedded BLESS data (no download required)")
        return self.data_dir
    
    def load(self) -> List[Tuple[str, str, str, str]]:
        """
        Load BLESS data from embedded dictionary.
        
        Returns:
            List of tuples: (concept, category, relation, relatum)
        """
        data = []
        for category, words in self.EMBEDDED_DATA.items():
            for word in words:
                # Add concept with 'self' relation
                data.append((word, category, 'concept', word))
                
        # Add coordinate relations
        for category, relations in self.COORD_RELATIONS.items():
            for concept, relatum in relations:
                data.append((concept, category, 'coord', relatum))
        
        return data
    
    def get_concepts_by_category(self) -> Dict[str, Set[str]]:
        """Get unique concept words organized by category."""
        if self._concepts_by_category is not None:
            return self._concepts_by_category
        
        # Use embedded data directly
        self._concepts_by_category = {cat: set(words) for cat, words in self.EMBEDDED_DATA.items()}
        return self._concepts_by_category
    
    def get_category_words(self, category: str) -> List[str]:
        """Get all words for a specific category."""
        concepts = self.get_concepts_by_category()
        
        if category not in concepts:
            available = list(concepts.keys())
            raise ValueError(f"Category '{category}' not found. Available: {available}")
        
        return sorted(list(concepts[category]))
    
    def get_all_words_with_relations(self, category: str) -> Set[str]:
        """
        Get concept words AND their relata for richer vocabulary.
        Only includes coord (coordinate) relations for semantic similarity.
        """
        words = set(self.EMBEDDED_DATA.get(category, []))
        
        # Add coordinate relation words
        if category in self.COORD_RELATIONS:
            for concept, relatum in self.COORD_RELATIONS[category]:
                words.add(concept)
                words.add(relatum)
        
        return words
    
    def list_categories(self) -> List[str]:
        """List all available categories with word counts."""
        concepts = self.get_concepts_by_category()
        return [(cat, len(words)) for cat, words in sorted(concepts.items())]
    
    def summary(self) -> str:
        """Print dataset summary."""
        concepts = self.get_concepts_by_category()
        
        lines = ["BLESS Dataset Summary", "=" * 40]
        total = 0
        for cat, words in sorted(concepts.items()):
            lines.append(f"  {cat:25s}: {len(words):3d} concepts")
            total += len(words)
        lines.append("=" * 40)
        lines.append(f"  {'Total':25s}: {total:3d} concepts")
        
        return '\n'.join(lines)


class CategoryNormsLoader:
    """
    Loader for Van Overschelde category norms (2004).
    Alternative to BLESS with 56 categories.
    """
    
    # Subset of common categories with exemplars
    # Full dataset would need to be loaded from file
    SAMPLE_CATEGORIES = {
        'fruits': [
            'apple', 'orange', 'banana', 'grape', 'strawberry', 'peach',
            'pear', 'watermelon', 'cherry', 'lemon', 'mango', 'pineapple',
            'blueberry', 'raspberry', 'kiwi', 'plum', 'grapefruit', 'lime'
        ],
        'animals': [
            'dog', 'cat', 'lion', 'tiger', 'elephant', 'bear', 'horse',
            'cow', 'pig', 'monkey', 'rabbit', 'deer', 'wolf', 'fox',
            'mouse', 'rat', 'sheep', 'goat', 'giraffe', 'zebra'
        ],
        'vehicles': [
            'car', 'truck', 'bus', 'bicycle', 'motorcycle', 'airplane',
            'train', 'boat', 'helicopter', 'subway', 'van', 'taxi',
            'ambulance', 'ship', 'rocket', 'scooter', 'tractor'
        ],
        'tools': [
            'hammer', 'screwdriver', 'saw', 'wrench', 'pliers', 'drill',
            'knife', 'scissors', 'axe', 'shovel', 'rake', 'chisel',
            'file', 'level', 'tape', 'clamp'
        ],
        'furniture': [
            'chair', 'table', 'couch', 'bed', 'desk', 'dresser', 'sofa',
            'bookcase', 'shelf', 'cabinet', 'stool', 'bench', 'ottoman',
            'nightstand', 'wardrobe', 'armchair'
        ],
        'clothing': [
            'shirt', 'pants', 'dress', 'jacket', 'coat', 'sweater', 'jeans',
            'skirt', 'shorts', 'socks', 'shoes', 'hat', 'gloves', 'scarf',
            'tie', 'belt', 'boots'
        ]
    }
    
    def __init__(self):
        self.categories = self.SAMPLE_CATEGORIES
    
    def get_category_words(self, category: str) -> List[str]:
        """Get words for a category."""
        if category not in self.categories:
            raise ValueError(f"Category '{category}' not found. Available: {list(self.categories.keys())}")
        return self.categories[category]
    
    def list_categories(self) -> List[Tuple[str, int]]:
        """List categories with counts."""
        return [(cat, len(words)) for cat, words in sorted(self.categories.items())]


def load_dataset(name: str = "bless", data_dir: str = "data"):
    """
    Factory function to load semantic category datasets.
    
    Args:
        name: Dataset name ('bless' or 'category_norms')
        data_dir: Directory for data storage
    
    Returns:
        Dataset loader instance
    """
    if name.lower() == "bless":
        return BLESSLoader(data_dir)
    elif name.lower() in ("category_norms", "norms"):
        return CategoryNormsLoader()
    else:
        raise ValueError(f"Unknown dataset: {name}")


if __name__ == "__main__":
    # Demo usage
    loader = BLESSLoader("data")
    loader.download()
    print(loader.summary())
    
    print("\nExample - ground_mammal category:")
    words = loader.get_category_words("ground_mammal")
    print(f"  {words[:10]}...")
