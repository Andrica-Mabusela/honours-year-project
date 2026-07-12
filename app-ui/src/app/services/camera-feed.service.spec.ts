import { TestBed } from '@angular/core/testing';

import { CameraFeedService } from './camera-feed.service';

describe('CameraFeedService', () => {
  let service: CameraFeedService;

  beforeEach(() => {
    TestBed.configureTestingModule({});
    service = TestBed.inject(CameraFeedService);
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });
});
