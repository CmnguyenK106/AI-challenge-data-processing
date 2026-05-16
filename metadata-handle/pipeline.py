import json
import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
import psycopg2.sql as sql


@dataclass
class DatabaseConfig:
    """Database connection configuration"""
    host: str
    dbname: str
    port: int
    user: str
    password: str
    
    def get_connection_string(self) -> str:
        return f"host={self.host} dbname={self.dbname} port={self.port} user={self.user} password={self.password}"


class ObjectDetectionPipeline:
    """Pipeline to process object detection dataset and store in PostgreSQL"""
    
    def __init__(self, db_config: DatabaseConfig):
        self.db_config = db_config
        self.connection = None
        self.setup_logging()
    
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('pipeline.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def connect_database(self):
        """Establish database connection"""
        try:
            self.connection = psycopg2.connect(self.db_config.get_connection_string())
            self.connection.autocommit = False
            self.logger.info("Database connection established")
        except Exception as e:
            self.logger.error(f"Failed to connect to database: {e}")
            raise
    
    def disconnect_database(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            self.logger.info("Database connection closed")
    
    def create_database_schema(self):
        """Create all necessary tables and indexes"""
        
        # Enable PostGIS extension
        enable_postgis = """
        CREATE EXTENSION IF NOT EXISTS postgis;
        """
        
        # Create Videos table
        create_videos_table = """
        CREATE TABLE IF NOT EXISTS videos (
            video_id SERIAL PRIMARY KEY,
            video_name VARCHAR(255) UNIQUE NOT NULL,
            author VARCHAR(255),
            channel_id VARCHAR(255),
            channel_url TEXT,
            description TEXT,
            keywords TEXT[],
            length INTEGER,
            publish_date DATE,
            thumbnail_url TEXT,
            title VARCHAR(500),
            watch_url TEXT,
            total_keyframes INTEGER DEFAULT 0
        );
        """
        
        # Create Keyframes table
        create_keyframes_table = """
        CREATE TABLE IF NOT EXISTS keyframes (
            keyframe_id SERIAL PRIMARY KEY,
            video_id INTEGER REFERENCES videos(video_id) ON DELETE CASCADE,
            frame_number INTEGER NOT NULL,
            total_detections INTEGER DEFAULT 0,
            UNIQUE(video_id, frame_number)
        );
        """
        
        # Create Object_Classes table
        create_classes_table = """
        CREATE TABLE IF NOT EXISTS object_classes (
            class_id SERIAL PRIMARY KEY,
            class_code VARCHAR(50) UNIQUE NOT NULL,
            class_name VARCHAR(255) NOT NULL
        );
        """
        
        # Create Object_Detections table
        create_detections_table = """
        CREATE TABLE IF NOT EXISTS object_detections (
            detection_id SERIAL PRIMARY KEY,
            keyframe_id INTEGER REFERENCES keyframes(keyframe_id) ON DELETE CASCADE,
            class_id INTEGER REFERENCES object_classes(class_id),
            class_name VARCHAR(255),
            entity_name VARCHAR(255),
            confidence_score DECIMAL(10, 8),
            bbox_x1 DECIMAL(10, 8),
            bbox_y1 DECIMAL(10, 8),
            bbox_x2 DECIMAL(10, 8),
            bbox_y2 DECIMAL(10, 8),
            bbox_geometry GEOMETRY(POLYGON, 4326),
            bbox_area DECIMAL(15, 8),
            bbox_center_x DECIMAL(10, 8),
            bbox_center_y DECIMAL(10, 8)
        );
        """
        
        # Create indexes for performance
        create_indexes = """
        -- Video indexes
        CREATE INDEX IF NOT EXISTS idx_videos_video_name ON videos(video_name);
        CREATE INDEX IF NOT EXISTS idx_videos_channel_id ON videos(channel_id);
        CREATE INDEX IF NOT EXISTS idx_videos_publish_date ON videos(publish_date);
        CREATE INDEX IF NOT EXISTS idx_videos_keywords ON videos USING GIN(keywords);
        CREATE INDEX IF NOT EXISTS idx_videos_title_description ON videos USING GIN(to_tsvector('english', title || ' ' || COALESCE(description, '')));
        
        -- Keyframe indexes
        CREATE INDEX IF NOT EXISTS idx_keyframes_video_id ON keyframes(video_id);
        CREATE INDEX IF NOT EXISTS idx_keyframes_frame_number ON keyframes(frame_number);
        CREATE INDEX IF NOT EXISTS idx_keyframes_video_frame ON keyframes(video_id, frame_number);
        
        -- Object class indexes
        CREATE INDEX IF NOT EXISTS idx_classes_class_code ON object_classes(class_code);
        CREATE INDEX IF NOT EXISTS idx_classes_class_name ON object_classes(class_name);
        
        -- Detection indexes
        CREATE INDEX IF NOT EXISTS idx_detections_keyframe_id ON object_detections(keyframe_id);
        CREATE INDEX IF NOT EXISTS idx_detections_class_name ON object_detections(class_name);
        CREATE INDEX IF NOT EXISTS idx_detections_confidence ON object_detections(confidence_score DESC);
        CREATE INDEX IF NOT EXISTS idx_detections_class_confidence ON object_detections(class_name, confidence_score DESC);
        CREATE INDEX IF NOT EXISTS idx_detections_bbox_geometry ON object_detections USING GIST(bbox_geometry);
        """
        
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(enable_postgis)
                cursor.execute(create_videos_table)
                cursor.execute(create_keyframes_table)
                cursor.execute(create_classes_table)
                cursor.execute(create_detections_table)
                cursor.execute(create_indexes)
                
            self.connection.commit()
            self.logger.info("Database schema created successfully")
            
        except Exception as e:
            self.connection.rollback()
            self.logger.error(f"Failed to create database schema: {e}")
            raise
    
    def extract_video_name_from_filename(self, filename: str) -> str:
        """Extract video name from JSON filename"""
        # Remove .json extension
        return Path(filename).stem
    
    def extract_frame_number_from_filename(self, filename: str) -> int:
        """Extract frame number from keyframe JSON filename"""
        # Remove .json extension and convert to int
        frame_str = Path(filename).stem
        try:
            return int(frame_str)
        except ValueError:
            # If filename has non-numeric parts, extract numbers using regex
            # Pattern \d+ matches one or more digits
            numbers = re.findall(r'\d+', frame_str)
            return int(numbers[0]) if numbers else 1
    
    def parse_date_string(self, date_str: str) -> Optional[datetime]:
        """Parse date string to datetime object"""
        try:
            # Handle format like "01/08/2024"
            return datetime.strptime(date_str, "%d/%m/%Y").date()
        except (ValueError, TypeError):
            self.logger.warning(f"Could not parse date: {date_str}")
            return None
    
    def load_video_metadata(self, video_json_path: str) -> Dict:
        """Load and parse video metadata JSON file"""
        try:
            with open(video_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Extract video name from filename
            video_name = self.extract_video_name_from_filename(os.path.basename(video_json_path))
            
            # Process the data
            processed_data = {
                'video_name': video_name,
                'author': data.get('author'),
                'channel_id': data.get('channel_id'),
                'channel_url': data.get('channel_url'),
                'description': data.get('description'),
                'keywords': data.get('keywords', []),
                'length': data.get('length'),
                'publish_date': self.parse_date_string(data.get('publish_date')),
                'thumbnail_url': data.get('thumbnail_url'),
                'title': data.get('title'),
                'watch_url': data.get('watch_url')
            }
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"Failed to load video metadata from {video_json_path}: {e}")
            raise
    
    def load_keyframe_detections(self, keyframe_json_path: str) -> Dict:
        """Load and parse keyframe detection JSON file"""
        try:
            with open(keyframe_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract frame number from filename
            frame_number = self.extract_frame_number_from_filename(os.path.basename(keyframe_json_path))
            
            return {
                'frame_number': frame_number,
                'detection_scores': data.get('detection_scores', []),
                'detection_class_names': data.get('detection_class_names', []),
                'detection_class_entities': data.get('detection_class_entities', []),
                'detection_boxes': data.get('detection_boxes', []),
                'detection_class_labels': data.get('detection_class_labels', [])
            }
            
        except Exception as e:
            self.logger.error(f"Failed to load keyframe data from {keyframe_json_path}: {e}")
            raise
    
    def insert_or_get_video(self, video_data: Dict) -> int:
        """Insert video data and return video_id"""
        insert_query = """
        INSERT INTO videos (video_name, author, channel_id, channel_url, description, 
                           keywords, length, publish_date, thumbnail_url, title, watch_url)
        VALUES (%(video_name)s, %(author)s, %(channel_id)s, %(channel_url)s, %(description)s,
                %(keywords)s, %(length)s, %(publish_date)s, %(thumbnail_url)s, %(title)s, %(watch_url)s)
        ON CONFLICT (video_name) 
        DO UPDATE SET 
            author = EXCLUDED.author,
            channel_id = EXCLUDED.channel_id,
            channel_url = EXCLUDED.channel_url,
            description = EXCLUDED.description,
            keywords = EXCLUDED.keywords,
            length = EXCLUDED.length,
            publish_date = EXCLUDED.publish_date,
            thumbnail_url = EXCLUDED.thumbnail_url,
            title = EXCLUDED.title,
            watch_url = EXCLUDED.watch_url
        RETURNING video_id;
        """
        
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(insert_query, video_data)
                result = cursor.fetchone()
                return result[0] if result else None
                
        except Exception as e:
            self.logger.error(f"Failed to insert video: {e}")
            raise
    
    def insert_or_get_object_classes(self, class_codes: List[str], class_names: List[str]) -> Dict[str, int]:
        """Insert object classes and return mapping of class_code to class_id"""
        
        # Prepare unique classes
        unique_classes = {}
        for code, name in zip(class_codes, class_names):
            if code not in unique_classes:
                unique_classes[code] = name
        
        # Insert classes
        insert_query = """
        INSERT INTO object_classes (class_code, class_name)
        VALUES %s
        ON CONFLICT (class_code) DO NOTHING;
        """
        
        select_query = """
        SELECT class_code, class_id FROM object_classes WHERE class_code = ANY(%s);
        """
        
        try:
            with self.connection.cursor() as cursor:
                # Insert new classes
                class_data = [(code, name) for code, name in unique_classes.items()]
                if class_data:
                    execute_values(cursor, insert_query, class_data)
                
                # Get class_id mapping
                cursor.execute(select_query, (list(unique_classes.keys()),))
                class_mapping = {row[0]: row[1] for row in cursor.fetchall()}
                
                return class_mapping
                
        except Exception as e:
            self.logger.error(f"Failed to insert object classes: {e}")
            raise
    
    def calculate_bbox_properties(self, bbox: List[str]) -> Tuple[float, float, float]:
        """Calculate bounding box area, center coordinates, and create geometry"""
        y1, x1, y2, x2 = [float(coord) for coord in bbox]
        
        # Calculate area (normalized coordinates)
        area = (x2 - x1) * (y2 - y1)
        
        # Calculate center
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        return area, center_x, center_y
    
    def create_bbox_geometry_wkt(self, bbox: List[str]) -> str:
        """Create WKT polygon from bounding box coordinates"""
        y1, x1, y2, x2 = [float(coord) for coord in bbox]
        
        # Create polygon WKT (assuming normalized coordinates 0-1, converting to degrees for PostGIS)
        # You might want to adjust this based on your coordinate system
        wkt = f"POLYGON(({x1} {y1}, {x2} {y1}, {x2} {y2}, {x1} {y2}, {x1} {y1}))"
        return wkt
    
    def insert_keyframe_and_detections(self, video_id: int, keyframe_data: Dict, class_mapping: Dict[str, int]):
        """Insert keyframe and its detections"""
        
        # Insert keyframe
        keyframe_query = """
        INSERT INTO keyframes (video_id, frame_number, total_detections)
        VALUES (%s, %s, %s)
        ON CONFLICT (video_id, frame_number)
        DO UPDATE SET total_detections = EXCLUDED.total_detections
        RETURNING keyframe_id;
        """
        
        total_detections = len(keyframe_data['detection_scores'])
        
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(keyframe_query, (video_id, keyframe_data['frame_number'], total_detections))
                keyframe_id = cursor.fetchone()[0]
                
                # Prepare detection data
                detection_data = []
                
                for i in range(total_detections):
                    class_code = keyframe_data['detection_class_names'][i]
                    class_id = class_mapping.get(class_code)
                    entity_name = keyframe_data['detection_class_entities'][i]
                    confidence = float(keyframe_data['detection_scores'][i])
                    bbox = keyframe_data['detection_boxes'][i]
                    
                    # Calculate bbox properties
                    bbox_area, center_x, center_y = self.calculate_bbox_properties(bbox)
                    bbox_wkt = self.create_bbox_geometry_wkt(bbox)
                    
                    y1, x1, y2, x2 = [float(coord) for coord in bbox]
                    
                    detection_data.append((
                        keyframe_id,
                        class_id,
                        entity_name,
                        entity_name,  # class_name same as entity_name
                        confidence,
                        x1, y1, x2, y2,  # bbox coordinates
                        bbox_wkt,  # geometry as WKT
                        bbox_area,
                        center_x,
                        center_y
                    ))
                
                # Insert all detections
                if detection_data:
                    detection_query_with_geom = """
                    INSERT INTO object_detections 
                    (keyframe_id, class_id, entity_name, class_name, confidence_score,
                     bbox_x1, bbox_y1, bbox_x2, bbox_y2, bbox_geometry, bbox_area, 
                     bbox_center_x, bbox_center_y)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, ST_GeomFromText(%s, 4326), %s, %s, %s);
                    """
                    
                    for detection in detection_data:
                        cursor.execute(detection_query_with_geom, detection)
                
                return keyframe_id
                
        except Exception as e:
            self.logger.error(f"Failed to insert keyframe and detections: {e}")
            raise
    
    def update_video_keyframe_count(self, video_id: int):
        """Update total keyframe count for video"""
        update_query = """
        UPDATE videos 
        SET total_keyframes = (
            SELECT COUNT(*) FROM keyframes WHERE video_id = %s
        )
        WHERE video_id = %s;
        """
        
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(update_query, (video_id, video_id))
                
        except Exception as e:
            self.logger.error(f"Failed to update keyframe count: {e}")
            raise
    
    def process_video_dataset(self, dataset_dir: str):
        """Process entire dataset of videos and keyframes from a single directory"""
        
        dataset_dir = Path(dataset_dir)
        
        # Get all JSON files in the directory
        all_json_files = list(dataset_dir.glob("*.json"))
        self.logger.info(f"Found {len(all_json_files)} JSON files in dataset")
        
        # Separate video metadata files from keyframe files
        video_metadata_files = []
        keyframe_files = []
        
        for json_file in all_json_files:
            filename = json_file.name
            
            # Video metadata files typically have format like L21_V001.json (contain letters and underscores)
            # Keyframe files have format like 001.json (purely numeric)
            if re.match(r'^\d+\.json$', filename):
                # This is a keyframe file (purely numeric)
                keyframe_files.append(json_file)
            else:
                # This is likely a video metadata file
                video_metadata_files.append(json_file)
        
        self.logger.info(f"Identified {len(video_metadata_files)} video metadata files and {len(keyframe_files)} keyframe files")
        
        # Group keyframe files by their potential video association
        # Since we don't have subdirectories, we'll process all keyframes for each video
        keyframe_files.sort(key=lambda x: int(x.stem))  # Sort by frame number
        
        processed_videos = 0
        processed_keyframes = 0
        
        try:
            # Process each video metadata file
            for video_file in video_metadata_files:
                self.logger.info(f"Processing video: {video_file.name}")
                
                # Load video metadata
                video_data = self.load_video_metadata(str(video_file))
                video_id = self.insert_or_get_video(video_data)
                
                # For this approach, we'll associate ALL keyframe files with each video
                # If you have a different way to associate keyframes with videos, modify here
                self.logger.info(f"Processing {len(keyframe_files)} keyframe files for video {video_data['video_name']}")
                
                processed_keyframes += self._process_video_keyframes(
                    video_id, keyframe_files, video_data['video_name']
                )
                
                # Update video keyframe count
                self.update_video_keyframe_count(video_id)
                
                # Commit after each video
                self.connection.commit()
                processed_videos += 1
                
                self.logger.info(f"Completed video {video_data['video_name']}")
        
        except Exception as e:
            self.connection.rollback()
            self.logger.error(f"Error processing dataset: {e}")
            raise
        
        self.logger.info(f"Dataset processing completed: {processed_videos} videos, {processed_keyframes} keyframes")
    
    def process_video_dataset_structured(self, video_metadata_dir: str, object_data_dir: str):
        """
        Process dataset with separate directories for video metadata and object data
        
        Args:
            video_metadata_dir: Directory containing video metadata JSON files (e.g., L21_V001.json)
            object_data_dir: Directory containing subdirectories for each video with keyframe JSON files
        """
        
        video_metadata_dir = Path(video_metadata_dir)
        object_data_dir = Path(object_data_dir)
        
        # Get video metadata files
        video_files = list(video_metadata_dir.glob("*.json"))
        self.logger.info(f"Found {len(video_files)} video metadata files")
        
        processed_videos = 0
        processed_keyframes = 0
        
        try:
            for video_file in video_files:
                self.logger.info(f"Processing video: {video_file.name}")
                
                # Load video metadata
                video_data = self.load_video_metadata(str(video_file))
                video_id = self.insert_or_get_video(video_data)
                
                # Find corresponding object data directory
                video_name = video_data['video_name']
                object_dir = object_data_dir / video_name
                
                if not object_dir.exists():
                    self.logger.warning(f"Object data directory not found for video {video_name}: {object_dir}")
                    continue
                
                # Get keyframe files for this video
                keyframe_files = list(object_dir.glob("*.json"))
                if not keyframe_files:
                    self.logger.warning(f"No keyframe files found in {object_dir}")
                    continue
                
                self.logger.info(f"Processing {len(keyframe_files)} keyframe files for video {video_name}")
                
                processed_keyframes += self._process_video_keyframes(
                    video_id, keyframe_files, video_name
                )
                
                # Update video keyframe count
                self.update_video_keyframe_count(video_id)
                
                # Commit after each video
                self.connection.commit()
                processed_videos += 1
                
                self.logger.info(f"Completed video {video_name}")
        
        except Exception as e:
            self.connection.rollback()
            self.logger.error(f"Error processing dataset: {e}")
            raise
        
        self.logger.info(f"Dataset processing completed: {processed_videos} videos, {processed_keyframes} keyframes")
    
    def _process_video_keyframes(self, video_id: int, keyframe_files: List[Path], video_name: str) -> int:
        """Helper method to process keyframes for a single video"""
        
        # Collect all unique classes from keyframes first
        all_class_codes = []
        all_class_names = []
        keyframes_data = []
        
        # Load all keyframe data
        for keyframe_file in keyframe_files:
            try:
                keyframe_data = self.load_keyframe_detections(str(keyframe_file))
                keyframes_data.append(keyframe_data)
                all_class_codes.extend(keyframe_data['detection_class_names'])
                all_class_names.extend(keyframe_data['detection_class_entities'])
            except Exception as e:
                self.logger.warning(f"Failed to process keyframe {keyframe_file.name}: {e}")
                continue
        
        if not keyframes_data:
            self.logger.warning(f"No valid keyframes found for video {video_name}")
            return 0
        
        # Insert object classes and get mapping
        class_mapping = self.insert_or_get_object_classes(all_class_codes, all_class_names)
        
        # Process each keyframe
        processed_count = 0
        for keyframe_data in keyframes_data:
            try:
                self.insert_keyframe_and_detections(video_id, keyframe_data, class_mapping)
                processed_count += 1
            except Exception as e:
                self.logger.error(f"Failed to insert keyframe {keyframe_data['frame_number']}: {e}")
                continue
        
        self.logger.info(f"Completed video {video_name}: {processed_count} keyframes")
        return processed_count
    
    def get_database_statistics(self):
        """Print database statistics"""
        stats_queries = [
            ("Videos", "SELECT COUNT(*) FROM videos"),
            ("Keyframes", "SELECT COUNT(*) FROM keyframes"),
            ("Object Classes", "SELECT COUNT(*) FROM object_classes"),
            ("Object Detections", "SELECT COUNT(*) FROM object_detections"),
            ("Avg Detections per Keyframe", "SELECT AVG(total_detections) FROM keyframes"),
            ("Top 5 Object Classes", """
                SELECT class_name, COUNT(*) as count 
                FROM object_detections 
                GROUP BY class_name 
                ORDER BY count DESC 
                LIMIT 5
            """)
        ]
        
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                self.logger.info("=== Database Statistics ===")
                
                for stat_name, query in stats_queries:
                    cursor.execute(query)
                    result = cursor.fetchall()
                    
                    if stat_name == "Top 5 Object Classes":
                        self.logger.info(f"{stat_name}:")
                        for row in result:
                            self.logger.info(f"  {row['class_name']}: {row['count']}")
                    else:
                        value = result[0][0] if result else 0
                        self.logger.info(f"{stat_name}: {value}")
                        
        except Exception as e:
            self.logger.error(f"Failed to get database statistics: {e}")


def main():
    """Main execution function"""
    
    # Database configuration
    db_config = DatabaseConfig(
        host="localhost",          # Replace with your host
        dbname="chatbot_metadata", # Replace with your database name
        port=5432,                # Replace with your port
        user="user",     # Replace with your username
        password="chatbot"   # Replace with your password
    )
    
    # Dataset paths - choose one of the following approaches:
    
    # Approach 1: Single directory with all JSON files
    #dataset_dir = "/path/to/dataset"  # Directory containing all JSON files
    
    #Approach 2: Separate directories for metadata and object data
    video_metadata_dir = r"D:\Datasets\Metadata_handle\media-info-aic25-b1\media-info"  # Directory containing L21_V001.json files
    object_data_dir = r"D:\Datasets\Metadata_handle\objects-aic25-b1\objects"  # Directory containing video subdirs with keyframe files
    
    # Initialize pipeline
    pipeline = ObjectDetectionPipeline(db_config)
    
    try:
        # Connect to database
        pipeline.connect_database()
        
        # Create database schema
        pipeline.create_database_schema()
        
        # Process the dataset - choose one approach:
        
        # Approach 1: Single directory
        #pipeline.process_video_dataset(dataset_dir)
        
        # Approach 2: Structured directories (uncomment and comment out approach 1)
        pipeline.process_video_dataset_structured(video_metadata_dir, object_data_dir)
        
        # Show statistics
        pipeline.get_database_statistics()
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        raise
    
    finally:
        # Clean up
        pipeline.disconnect_database()


def validate_dataset_structure(video_metadata_dir: str, object_data_dir: str):
    """
    Validate dataset structure and show mapping between video metadata and object data
    """
    video_metadata_dir = Path(video_metadata_dir)
    object_data_dir = Path(object_data_dir)
    
    print("=== Dataset Structure Validation ===")
    
    # Check video metadata files
    video_files = list(video_metadata_dir.glob("*.json"))
    print(f"Video metadata files found: {len(video_files)}")
    
    # Check object data directories
    object_dirs = [d for d in object_data_dir.iterdir() if d.is_dir()]
    print(f"Object data directories found: {len(object_dirs)}")
    
    # Show mapping
    print("\n=== Video to Object Directory Mapping ===")
    for video_file in video_files[:5]:  # Show first 5 as example
        video_name = Path(video_file).stem  # Extract name without .json
        object_dir = object_data_dir / video_name
        
        if object_dir.exists():
            keyframe_count = len(list(object_dir.glob("*.json")))
            print(f"✓ {video_file.name} -> {video_name}/ ({keyframe_count} keyframes)")
        else:
            print(f"✗ {video_file.name} -> {video_name}/ (MISSING)")
    
    if len(video_files) > 5:
        print(f"... and {len(video_files) - 5} more video files")
    
    # Show object directories without corresponding metadata
    print(f"\n=== Object Directories Without Metadata ===")
    video_names = {Path(vf).stem for vf in video_files}
    orphaned_dirs = []
    
    for obj_dir in object_dirs:
        if obj_dir.name not in video_names:
            keyframe_count = len(list(obj_dir.glob("*.json")))
            orphaned_dirs.append((obj_dir.name, keyframe_count))
    
    if orphaned_dirs:
        for dir_name, count in orphaned_dirs[:5]:
            print(f"- {dir_name}/ ({count} keyframes)")
        if len(orphaned_dirs) > 5:
            print(f"... and {len(orphaned_dirs) - 5} more orphaned directories")
    else:
        print("No orphaned object directories found.")
    
    return len(video_files), len(object_dirs), len(orphaned_dirs)


if __name__ == "__main__":
    main()