import { Component, OnInit } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { CameraFeedService } from '../services/camera-feed.service';
import { Chart } from 'chart.js/auto';

@Component({
  selector: 'app-home',
  standalone: true,
  imports: [],
  templateUrl: './home.component.html',
  styleUrl: './home.component.css'
})

export class HomeComponent {

    // DOM refs — video
  private video!: HTMLVideoElement;

  constructor() {
    console.log("constructor called")
  }

  ngOnInit(): void {
    this.resolveDOM();
  }

  private resolveDOM(): void {
    this.video = document.getElementById("mainVideo") as HTMLVideoElement;
  }

  public togglePlay(): void {
      this.video.play()
  }

  ngAfterViewInit() {

    new Chart("threatDetection-piechart", {
      type: "pie",
      data: {
        labels: ["Threats", "Non-Threat"],
        datasets: [{
          data: [30, 70]
        }]
      }
    });

  }

}
