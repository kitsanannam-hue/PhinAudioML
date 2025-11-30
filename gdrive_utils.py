import os
import json
import requests
from typing import List, Dict, Any, Optional
import tempfile


class GoogleDriveClient:
    def __init__(self):
        self.base_url = "https://www.googleapis.com/drive/v3"
        self.upload_url = "https://www.googleapis.com/upload/drive/v3"
        self._access_token = None
        self._connection_settings = None
    
    def _get_replit_token(self) -> str:
        repl_identity = os.environ.get('REPL_IDENTITY')
        web_repl_renewal = os.environ.get('WEB_REPL_RENEWAL')
        
        if repl_identity:
            return f'repl {repl_identity}'
        elif web_repl_renewal:
            return f'depl {web_repl_renewal}'
        else:
            raise ValueError('X_REPLIT_TOKEN not found for repl/depl')
    
    def _get_access_token(self) -> str:
        if self._connection_settings:
            expires_at = self._connection_settings.get('settings', {}).get('expires_at')
            if expires_at:
                from datetime import datetime
                if datetime.fromisoformat(expires_at.replace('Z', '+00:00')) > datetime.now().astimezone():
                    access_token = self._connection_settings.get('settings', {}).get('access_token')
                    if access_token:
                        return access_token
        
        hostname = os.environ.get('REPLIT_CONNECTORS_HOSTNAME')
        if not hostname:
            raise ValueError('REPLIT_CONNECTORS_HOSTNAME not set')
        
        x_replit_token = self._get_replit_token()
        
        response = requests.get(
            f'https://{hostname}/api/v2/connection?include_secrets=true&connector_names=google-drive',
            headers={
                'Accept': 'application/json',
                'X_REPLIT_TOKEN': x_replit_token
            }
        )
        
        data = response.json()
        items = data.get('items', [])
        
        if not items:
            raise ValueError('Google Drive not connected')
        
        self._connection_settings = items[0]
        
        settings = self._connection_settings.get('settings', {})
        access_token = settings.get('access_token')
        
        if not access_token:
            oauth = settings.get('oauth', {})
            credentials = oauth.get('credentials', {})
            access_token = credentials.get('access_token')
        
        if not access_token:
            raise ValueError('Google Drive access token not found')
        
        return access_token
    
    def _get_headers(self) -> Dict[str, str]:
        token = self._get_access_token()
        return {
            'Authorization': f'Bearer {token}',
            'Accept': 'application/json'
        }
    
    def list_files(self, query: str = None, page_size: int = 100, 
                   folder_id: str = None) -> List[Dict[str, Any]]:
        params = {
            'pageSize': page_size,
            'fields': 'files(id, name, mimeType, size, createdTime, modifiedTime, parents)'
        }
        
        q_parts = []
        if query:
            q_parts.append(query)
        if folder_id:
            q_parts.append(f"'{folder_id}' in parents")
        
        if q_parts:
            params['q'] = ' and '.join(q_parts)
        
        response = requests.get(
            f'{self.base_url}/files',
            headers=self._get_headers(),
            params=params
        )
        
        response.raise_for_status()
        return response.json().get('files', [])
    
    def list_audio_files(self, folder_id: str = None) -> List[Dict[str, Any]]:
        query = "(mimeType contains 'audio/' or name contains '.wav' or name contains '.mp3')"
        return self.list_files(query=query, folder_id=folder_id)
    
    def list_folders(self, parent_id: str = None) -> List[Dict[str, Any]]:
        query = "mimeType = 'application/vnd.google-apps.folder'"
        return self.list_files(query=query, folder_id=parent_id)
    
    def download_file(self, file_id: str) -> bytes:
        response = requests.get(
            f'{self.base_url}/files/{file_id}?alt=media',
            headers=self._get_headers()
        )
        response.raise_for_status()
        return response.content
    
    def download_file_to_path(self, file_id: str, destination_path: str):
        content = self.download_file(file_id)
        with open(destination_path, 'wb') as f:
            f.write(content)
        return destination_path
    
    def get_file_metadata(self, file_id: str) -> Dict[str, Any]:
        response = requests.get(
            f'{self.base_url}/files/{file_id}',
            headers=self._get_headers(),
            params={'fields': 'id, name, mimeType, size, createdTime, modifiedTime, parents'}
        )
        response.raise_for_status()
        return response.json()
    
    def create_folder(self, name: str, parent_id: str = None) -> Dict[str, Any]:
        metadata = {
            'name': name,
            'mimeType': 'application/vnd.google-apps.folder'
        }
        
        if parent_id:
            metadata['parents'] = [parent_id]
        
        response = requests.post(
            f'{self.base_url}/files',
            headers={**self._get_headers(), 'Content-Type': 'application/json'},
            json=metadata
        )
        response.raise_for_status()
        return response.json()
    
    def upload_file(self, file_path: str = None, file_bytes: bytes = None,
                    file_name: str = None, mime_type: str = None,
                    parent_id: str = None) -> Dict[str, Any]:
        if file_path:
            with open(file_path, 'rb') as f:
                file_bytes = f.read()
            if not file_name:
                file_name = os.path.basename(file_path)
        
        if not file_name:
            raise ValueError('file_name is required')
        
        metadata = {'name': file_name}
        if parent_id:
            metadata['parents'] = [parent_id]
        
        boundary = '----PhinAudioTrainerBoundary'
        
        body_parts = [
            f'--{boundary}',
            'Content-Type: application/json; charset=UTF-8',
            '',
            json.dumps(metadata),
            f'--{boundary}',
            f'Content-Type: {mime_type or "application/octet-stream"}',
            '',
        ]
        
        body = '\r\n'.join(body_parts).encode('utf-8') + b'\r\n' + file_bytes + f'\r\n--{boundary}--'.encode('utf-8')
        
        headers = self._get_headers()
        headers['Content-Type'] = f'multipart/related; boundary={boundary}'
        
        response = requests.post(
            f'{self.upload_url}/files?uploadType=multipart',
            headers=headers,
            data=body
        )
        response.raise_for_status()
        return response.json()
    
    def search_files(self, name_contains: str, folder_id: str = None) -> List[Dict[str, Any]]:
        query = f"name contains '{name_contains}'"
        return self.list_files(query=query, folder_id=folder_id)


def is_gdrive_connected() -> bool:
    try:
        client = GoogleDriveClient()
        client._get_access_token()
        return True
    except Exception:
        return False


def get_gdrive_client() -> GoogleDriveClient:
    return GoogleDriveClient()
