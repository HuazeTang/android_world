"""GELab Agent based on M3A."""

import os
import time
import sqlite3
from typing import Any, Optional
import numpy as np
from PIL import Image

from android_world.agents import m3a
from android_world.agents import infer
from android_world.env import interface

class LoggingLLMWrapper(infer.MultimodalLlmWrapper):
  """Wrapper to log LLM inputs to a SQLite database and save images to disk."""

  def __init__(self, wrapped: infer.MultimodalLlmWrapper, db_path: str, images_dir: str = 'agent_log_images'):
    self.wrapped = wrapped
    self.db_path = db_path
    self.images_dir = images_dir
    
    # Ensure images directory exists
    if not os.path.exists(self.images_dir):
      os.makedirs(self.images_dir)
      
    self._init_db()

  def _init_db(self):
    try:
      with sqlite3.connect(self.db_path) as conn:
        cursor = conn.cursor()
        # Main logs table
        cursor.execute('''
          CREATE TABLE IF NOT EXISTS llm_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            prompt TEXT,
            num_images INTEGER
          )
        ''')
        
        # Check for old schema and migrate if necessary (simple drop and recreate for dev tool)
        cursor.execute("PRAGMA table_info(log_images)")
        columns = [info[1] for info in cursor.fetchall()]
        if 'image_data' in columns:
            print("Warning: log_images table has old schema (blob). Dropping and recreating for path storage.")
            cursor.execute("DROP TABLE log_images")

        # Images table to store image paths
        cursor.execute('''
          CREATE TABLE IF NOT EXISTS log_images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_id INTEGER,
            image_index INTEGER,
            image_path TEXT,
            FOREIGN KEY(log_id) REFERENCES llm_logs(id)
          )
        ''')
        conn.commit()
    except Exception as e:
      print(f"Failed to initialize log db: {e}")

  def predict(
      self,
      text_prompt: str,
      **kwargs
  ) -> tuple[str, Optional[bool], Any]:
    self._log(text_prompt, [])
    return self.wrapped.predict(text_prompt, **kwargs)

  def predict_mm(
      self, 
      text_prompt: str, 
      images: list[np.ndarray],
      **kwargs
  ) -> tuple[str, Optional[bool], Any]:
    self._log(text_prompt, images)
    return self.wrapped.predict_mm(text_prompt, images, **kwargs)

  def _log(self, prompt: str, images: list[Any]):
    try:
      with sqlite3.connect(self.db_path) as conn:
        cursor = conn.cursor()
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        
        # Insert text log
        cursor.execute(
            'INSERT INTO llm_logs (timestamp, prompt, num_images) VALUES (?, ?, ?)',
            (timestamp, prompt, len(images))
        )
        log_id = cursor.lastrowid
        
        # Insert images
        for idx, img in enumerate(images):
          if isinstance(img, np.ndarray):
            # Generate filename: log_{log_id}_img_{idx}.jpg
            filename = f"log_{log_id}_img_{idx}.jpg"
            file_path = os.path.join(self.images_dir, filename)
            
            try:
                # Save image to disk
                image_pil = Image.fromarray(img)
                image_pil.save(file_path, "JPEG")
                
                # Store relative path (filename)
                cursor.execute(
                    'INSERT INTO log_images (log_id, image_index, image_path) VALUES (?, ?, ?)',
                    (log_id, idx, filename)
                )
            except Exception as img_err:
                print(f"Failed to save image {filename}: {img_err}")
          
        conn.commit()
    except Exception as e:
      print(f"Failed to write to log db: {e}")

class GELabAgent(m3a.M3A):
  """GELab-Zero-4B based agent."""

  def __init__(
      self,
      env: interface.AsyncEnv,
      llm: infer.MultimodalLlmWrapper,
      name: str = 'GELabAgent',
      wait_after_action_seconds: float = 2.0,
      debug: bool = False,
      db_path: str = 'agent_logs.db',
      images_dir: str = 'agent_log_images'
  ):
    # Only wrap the LLM if debug is True
    if debug:
      llm = LoggingLLMWrapper(llm, db_path, images_dir)
      
    super().__init__(env, llm, name, wait_after_action_seconds)
