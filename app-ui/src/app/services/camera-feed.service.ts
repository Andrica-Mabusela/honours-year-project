import { HttpClient } from '@angular/common/http';
import { Injectable } from '@angular/core';

@Injectable({
  providedIn: 'root'
})

export class CameraFeedService {

  constructor(private http: HttpClient) {}

  getFrames() {
    return this.http.get(
      'http://localhost:5000/video-feed',
      {
        responseType: 'blob'
      }
    );
  }
}