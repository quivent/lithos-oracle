#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
__device__ __forceinline__ float3 V(float x,float y,float z){return make_float3(x,y,z);}
__device__ __forceinline__ float3 add(float3 a,float3 b){return V(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ __forceinline__ float3 sub(float3 a,float3 b){return V(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ __forceinline__ float3 mul(float3 a,float s){return V(a.x*s,a.y*s,a.z*s);}
__device__ __forceinline__ float  dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ float3 cross3(float3 a,float3 b){return V(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ __forceinline__ float3 nrmz(float3 a){float l=sqrtf(dot3(a,a));return mul(a,1.0f/l);}

// the ported, verified scene: opUnion( sdSphere(p,1), sdPlane(p,(0,1,0),1) )
__device__ float scene(float3 p){
  float sph = sqrtf(dot3(p,p)) - 1.0f;   //  - √ · p p r
  float pln = p.y + 1.0f;                //  + · p n h   (n=(0,1,0), h=1)
  return fminf(sph, pln);                //  ▽
}
__device__ float3 normal(float3 p){
  float e=0.0015f;
  float dx=scene(V(p.x+e,p.y,p.z))-scene(V(p.x-e,p.y,p.z));
  float dy=scene(V(p.x,p.y+e,p.z))-scene(V(p.x,p.y-e,p.z));
  float dz=scene(V(p.x,p.y,p.z+e))-scene(V(p.x,p.y,p.z-e));
  return nrmz(V(dx,dy,dz));
}
__global__ void render(float* out,int W,int H){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=W*H) return;
  int x=i%W, y=i/W;
  float aspect=(float)W/(float)H;
  float u=((x+0.5f)/W-0.5f)*aspect*0.5f;   // 0.5 ~ terminal char aspect
  float v=(0.5f-(y+0.5f)/H);
  float3 ro=V(0.0f,1.1f,3.6f), ta=V(0.0f,0.15f,0.0f);
  float3 f=nrmz(sub(ta,ro)), r=nrmz(cross3(f,V(0,1,0))), up=cross3(r,f);
  float3 rd=nrmz(add(f, add(mul(r,u*1.25f), mul(up,v*1.25f))));
  float t=0.0f; int hit=0;
  for(int s=0;s<96;s++){ float3 p=add(ro,mul(rd,t)); float d=scene(p);
    if(d<0.001f){hit=1;break;} t+=d; if(t>25.0f) break; }
  float b=0.0f;
  if(hit){ float3 p=add(ro,mul(rd,t)); float3 Nn=normal(p);
    float3 L=nrmz(V(0.7f,0.9f,0.4f));
    float diff=fmaxf(dot3(Nn,L),0.0f);
    float fog=expf(-0.04f*t);
    b=(0.12f+0.88f*diff)*fog; }
  out[i]=b;
}
int main(int c,char**v){
  int W=atoi(v[1]),H=atoi(v[2]),n=W*H;
  float* d; cudaMalloc(&d,n*4);
  render<<<(n+255)/256,256>>>(d,W,H); cudaDeviceSynchronize();
  float* h=(float*)malloc(n*4); cudaMemcpy(h,d,n*4,cudaMemcpyDeviceToHost);
  FILE* g=fopen(v[3],"wb"); fwrite(h,4,n,g); fclose(g); return 0;
}
